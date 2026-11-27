# -*- coding: utf-8 -*-
"""AxolotlBetterFishing v3-probe —— 只用来收集数据，不改判定逻辑

和 v3 的唯一区别：小游戏阶段会把每一帧的指针位置、速度、预测值、是否命中
全部记下来，并测量「点击之后判定条多久消失」，用来反推真实的端到端延迟。

输出目录：脚本同级的 probe/<时间戳>/
  meta.txt          环境信息（分辨率/mss/pyautogui 版本/阈值/lead）
  games.csv         每局一行汇总
  samples_XXX.csv   每局逐帧数据
  click_XXX.png     点击瞬间的判定条截图
  after_XXX.png     点击 100ms 后的截图（看它有没有变成结算/失败画面）

跑法：python main_v3_probe.py  →  F4 开始，ESC 退出
建议至少钓 20~30 条，然后把整个 probe/<时间戳> 文件夹发我。
"""

import csv
import os
import time

import pyautogui
import keyboard
import threading
import numpy as np
from PIL import ImageGrab
from collections import deque
import tkinter as tk
from oclock import Timer

try:
    import mss
except ImportError:
    mss = None

try:
    import cv2
except ImportError:
    cv2 = None

# 采集时不要被 pyautogui 的 0.1s 尾巴干扰“点击后多久消失”的测量
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

ROW_TTL = 0.005
CLICK_LEAD = 0.06
BITE_DROP = 25

CAL_TOP = 520
CAL_HEIGHT = 200

SAVE_IMG_LIMIT = 40          # 只给前 40 局存图，避免占盘
POST_CLICK_WATCH = 1.5       # 点击后最多观察多久
NO_CLICK_TIMEOUT = 1.2       # 这么久看不到指针，认为这局已结束

scr_w, scr_h = pyautogui.size()
print(f"屏幕分辨率: {scr_w} x {scr_h}")

stop_event = threading.Event()
que = deque(maxlen=50)
ticks = [5, 10, 15, 20, 25]

_cal_printed = False

# ------------------------- 日志目录 -------------------------
SESSION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "probe", time.strftime("%Y%m%d_%H%M%S"))
os.makedirs(SESSION_DIR, exist_ok=True)
GAMES_CSV = os.path.join(SESSION_DIR, "games.csv")

with open(GAMES_CSV, "w", encoding="utf-8-sig", newline="") as f:
    csv.writer(f).writerow([
        "game", "target_y", "pointer_y", "ranges", "frames", "fps",
        "clicked", "click_t", "click_px", "click_pred", "click_v",
        "click_cost_ms", "px_inside", "click_range", "ended_after_click",
        "no_click_end",
    ])

with open(os.path.join(SESSION_DIR, "meta.txt"), "w", encoding="utf-8") as f:
    f.write(f"screen={scr_w}x{scr_h}\n")
    f.write(f"pyautogui={pyautogui.__version__}\n")
    f.write(f"mss={getattr(mss, '__version__', 'none')}\n")
    f.write(f"cv2={getattr(cv2, '__version__', 'none')}\n")
    f.write(f"CAL_TOP={CAL_TOP} CAL_HEIGHT={CAL_HEIGHT}\n")
    f.write(f"CLICK_LEAD={CLICK_LEAD} BITE_DROP={BITE_DROP}\n")
    f.write(f"ROW_TTL={ROW_TTL}\n")


def esc_watcher():
    pressed = False
    while True:
        now = keyboard.is_pressed('esc')
        if now and not pressed:
            stop_event.set()
            print("ESC 按下，退出循环")
        pressed = now
        time.sleep(0.05)


def sleep(sec):
    end = time.perf_counter() + sec
    while not stop_event.is_set():
        remain = end - time.perf_counter()
        if remain <= 0:
            return
        time.sleep(min(0.05, remain))


# ------------------------- 抓屏 -------------------------
class _Grabber:
    def __init__(self):
        if mss is None:
            self.sct = None
        else:
            factory = getattr(mss, "MSS", None) or getattr(mss, "mss")
            self.sct = factory()
        self.cache = {}

    def grab(self, region, ttl=0.0):
        now = time.perf_counter()
        if ttl > 0:
            hit = self.cache.get(region)
            if hit is not None and now - hit[0] < ttl:
                return hit[1]

        left, top, width, height = region
        if self.sct is not None:
            raw = self.sct.grab({"left": left, "top": top,
                                 "width": width, "height": height})
            img = np.ascontiguousarray(np.asarray(raw)[:, :, 2::-1])
        else:
            img = np.asarray(ImageGrab.grab(
                bbox=(left, top, left + width, top + height)).convert("RGB"))

        if ttl > 0:
            self.cache[region] = (now, img)
        return img


_grabber = _Grabber()


def _parse_color(color_hex):
    hex_str = color_hex.lstrip('#')
    if len(hex_str) != 6:
        raise ValueError("color_hex 必须是 '#RRGGBB' 或 'RRGGBB' 格式")
    try:
        return tuple(int(hex_str[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise ValueError("color_hex 包含无效的十六进制字符")


def _mask(img, rgb, tolerance):
    if cv2 is not None:
        lo = np.array([max(0, c - tolerance) for c in rgb], np.uint8)
        hi = np.array([min(255, c + tolerance) for c in rgb], np.uint8)
        return cv2.inRange(img, lo, hi) > 0
    diff = np.abs(img.astype(np.int16) - np.array(rgb, np.int16))
    return np.all(diff <= tolerance, axis=2)


def _ranges(mask1d):
    idx = np.flatnonzero(mask1d)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cut + 1]]
    ends = np.r_[idx[cut], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def find_x_ranges_on_line(y_coord=1240, hex_color="#34f250", tolerance=0):
    if y_coord < 0 or y_coord >= scr_h:
        return []
    target_rgb = _parse_color(hex_color)
    img = _grabber.grab((0, y_coord, scr_w, 1), ttl=ROW_TTL)
    mask = _mask(img, target_rgb, tolerance)
    return _ranges(mask.any(axis=0))


def find_pixels_by_rect(rect, color_hex, tolerance=0, return_absolute=True):
    x, y, width, height = rect
    if width <= 0 or height <= 0:
        raise ValueError("width 和 height 必须大于 0")

    target_color = _parse_color(color_hex)
    img = _grabber.grab((x, y, width, height))
    mask = _mask(img, target_color, tolerance)

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return []

    if return_absolute:
        xs = xs + x
        ys = ys + y
    return list(zip(xs.tolist(), ys.tolist()))


def calibrate_bar(retries=6):
    for attempt in range(retries):
        tol = 0 if attempt < retries - 2 else 3
        img = _grabber.grab((0, CAL_TOP, scr_w, CAL_HEIGHT))
        target_rows = _mask(img, (0x34, 0xF2, 0x50), tol).sum(axis=1)
        pointer_rows = _mask(img, (0x46, 0x47, 0x62), tol).sum(axis=1)

        if target_rows.any() and pointer_rows.any():
            return (CAL_TOP + int(target_rows.argmax()),
                    CAL_TOP + int(pointer_rows.argmax()))
        time.sleep(0.05)
    return None


def save_crop(path, center_y, half=20):
    try:
        top = max(0, center_y - half)
        height = min(scr_h - top, half * 2)
        img = _grabber.grab((0, top, scr_w, height))
        from PIL import Image
        Image.fromarray(img).save(path)
    except Exception as e:
        print("保存截图失败:", e)


root = tk.Tk()
root.withdraw()
overlay = tk.Toplevel(root)
overlay.overrideredirect(True)
overlay.attributes('-topmost', True)
overlay.attributes('-transparentcolor', 'white')
canvas = tk.Canvas(overlay, width=20, height=20, bg='white', highlightthickness=0)
canvas.pack()
canvas.create_oval(5, 5, 15, 15, fill='red', outline='red')

_dot_last = [0.0, None]


def update_point(x, y):
    x, y = int(x), int(y)
    now = time.perf_counter()
    if now - _dot_last[0] < 0.1:
        return
    if _dot_last[1] is not None:
        if abs(x - _dot_last[1][0]) <= 2 and abs(y - _dot_last[1][1]) <= 2:
            return
    _dot_last[0] = now
    _dot_last[1] = (x, y)
    overlay.geometry(f"+{x-10}+{y-10}")
    overlay.update_idletasks()


def record_game(idx, target_y, pointer_y, ranges, samples, click,
                ended_dt, no_click_end):
    path = os.path.join(SESSION_DIR, f"samples_{idx:03d}.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_rel", "dt", "px", "v", "pred", "inside", "grab_ms"])
        for row in samples:
            w.writerow(row)

    frames = len(samples)
    fps = 0.0
    if frames > 1:
        span = samples[-1][0] - samples[0][0]
        if span > 0:
            fps = frames / span

    if click:
        row = [
            idx, target_y, pointer_y, ranges, frames, round(fps, 1),
            1, round(click["t"], 4), click["px"], click["pred"], click["v"],
            round(click["cost"] * 1000, 2), click["px_inside"],
            click["rng"], ended_dt, 0,
        ]
    else:
        row = [idx, target_y, pointer_y, ranges, frames, round(fps, 1),
               0, "", "", "", "", "", "", "", "", 1 if no_click_end else 0]

    with open(GAMES_CSV, "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(row)

    if click:
        print(f"#{idx} 点击 px={click['px']:.0f} pred={click['pred']:.0f} "
              f"range={click['rng']} 消失={ended_dt if ended_dt else '未消失'} "
              f"fps={fps:.0f} 耗={click['cost']*1000:.1f}ms")
    else:
        print(f"#{idx} 未点击结束 帧数={frames} fps={fps:.0f}")


def main():
    global _cal_printed
    Bad = False
    game_idx = 0

    while not stop_event.is_set():
        Bad = False
        sleep(2)
        pyautogui.click(button="right")
        sleep(3)

        que.clear()
        diff = 0

        rect = (650, 240, 620, 500)
        wait = 0
        timer = Timer(interval=0.02)

        while True:
            pixels = find_pixels_by_rect(rect, "#000000", tolerance=2)
            point = [1920, 1080]
            for i in pixels:
                if i[0] < point[0]:
                    point = i

            update_point(point[0], point[1])

            que.append(point[1])
            diff = 0
            for i in ticks:
                if len(que) < i + 1:
                    continue
                diff = max(diff, que[-1] - que[-i])
            if diff > BITE_DROP:
                pyautogui.click(button="right")
                break

            if stop_event.is_set():
                break

            if wait >= 45:
                print("oh no!")
                pyautogui.press("f")
                sleep(1)
                pyautogui.press("f")
                sleep(1)
                Bad = True
                break

            wait += 0.02
            root.update()
            timer.checkpt()

        if Bad:
            continue

        sleep(1)

        rows = calibrate_bar()
        if rows is None:
            print("no fish")
            continue
        target_y, pointer_y = rows
        if not _cal_printed:
            print(f"标定：判定区 y={target_y}，指针 y={pointer_y}")
            _cal_printed = True

        ranges = find_x_ranges_on_line(target_y, "#34f250", 0)
        if not ranges:
            print("no fish")
            continue

        print("lets gooooo")
        game_idx += 1
        idx = game_idx

        t_start = time.perf_counter()
        samples = []
        track = deque(maxlen=6)
        click_info = None
        ended_dt = None
        no_click_end = False
        last_seen = None
        prev_t = None

        while not stop_event.is_set():
            t_grab = time.perf_counter()
            position = find_x_ranges_on_line(pointer_y, "#464762", 0)
            grab_dt = time.perf_counter() - t_grab

            now = time.perf_counter()
            if now - t_start > 40:          # 兜底，别让探针卡死
                no_click_end = True
                break

            if not position:
                if last_seen is not None and now - last_seen > NO_CLICK_TIMEOUT:
                    no_click_end = True
                    break
                continue

            last_seen = now
            px = (position[0][0] + position[0][1]) / 2

            if not track or abs(px - track[-1][1]) > 0.5:
                track.append((now, px))

            pred = px
            v = 0.0
            if len(track) >= 2:
                (t0, x0), (t1, x1) = track[-2], track[-1]
                dt = t1 - t0
                if dt > 0.02 and now - t1 < 0.15:
                    v = (x1 - x0) / dt
                    v = max(-2000.0, min(2000.0, v))
                    pred = px + v * CLICK_LEAD

            px_inside = False
            for i in ranges:
                if i[0] <= px <= i[1]:
                    px_inside = True
                    break

            hit_range = None
            for i in ranges:
                if i[0] <= pred <= i[1]:
                    hit_range = i
                    break

            dt_prev = 0.0 if prev_t is None else now - prev_t
            prev_t = now
            samples.append((round(now - t_start, 5), round(dt_prev, 5),
                            round(px, 2), round(v, 1), round(pred, 2),
                            int(px_inside), round(grab_dt * 1000, 2)))

            if hit_range is not None:
                t_click = time.perf_counter()
                pyautogui.click(button="right")
                cost = time.perf_counter() - t_click

                click_info = {
                    "t": t_click - t_start, "px": round(px, 2),
                    "pred": round(pred, 2), "v": round(v, 1),
                    "cost": cost, "px_inside": int(px_inside),
                    "rng": hit_range,
                }

                if idx <= SAVE_IMG_LIMIT:
                    save_crop(os.path.join(SESSION_DIR, f"click_{idx:03d}.png"),
                              pointer_y)

                # 从点击那一刻起算，观察判定条多久消失
                shot_done = idx > SAVE_IMG_LIMIT
                while time.perf_counter() - t_click < POST_CLICK_WATCH:
                    if stop_event.is_set():
                        break
                    if (not shot_done
                            and time.perf_counter() - t_click >= 0.1):
                        save_crop(
                            os.path.join(SESSION_DIR, f"after_{idx:03d}.png"),
                            pointer_y)
                        shot_done = True
                    if not find_x_ranges_on_line(pointer_y, "#464762", 0):
                        ended_dt = round(time.perf_counter() - t_click, 3)
                        break
                break

        record_game(idx, target_y, pointer_y, ranges, samples, click_info,
                    ended_dt, no_click_end)
        print("finish")

    print(f"日志已写入：{SESSION_DIR}")


threading.Thread(target=esc_watcher, daemon=True).start()

while True:
    while not keyboard.is_pressed('f4'):
        time.sleep(0.1)
    stop_event.clear()
    time.sleep(1)
    print("main")
    main()
    print(f"本段日志：{SESSION_DIR}")
