# -*- coding: utf-8 -*-
"""AxolotlBetterFishing v5 —— 每局实测延迟 + 分段测速

相对 v4：
  1. 延迟不再写死 0.16，每局点完都量一次「点击 → 判定条消失」，用指数
     滑动平均修到下一次用。相当于持续测 RTT，网络变了会自己跟上。
  2. 速度估计改成「分段回归」：检测到指针反向就丢掉反向前的样本，
     只用当前这一段的帧，避免在判定条两端估出个接近 0 的速度。
  3. 提前量 = 实测延迟 × 当前速度，所以快局提前得多、慢局提前得少。

其余的咬钩阈值、标定、红点节流、ESC 都和 v3/v4 一样。
"""

import pyautogui
import time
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

ROW_TTL = 0.005

# 延迟初值 + 自适应范围（秒）
LEAD_INIT = 0.16
LEAD_MIN = 0.08
LEAD_MAX = 0.30
LEAD_ALPHA = 0.3          # 新样本权重，越大跟得越快、越容易被单局抖动带偏

VEL_MAX_FRAMES = 8        # 速度样本窗口
VEL_MIN_POINTS = 3        # 至少几帧才能算速度
VEL_MIN_SPAN = 0.03       # 至少要覆盖多少秒

BITE_DROP = 25
CAL_TOP = 520
CAL_HEIGHT = 200

scr_w, scr_h = pyautogui.size()
print(f"屏幕分辨率: {scr_w} x {scr_h}")

stop_event = threading.Event()
que = deque(maxlen=50)
ticks = [5, 10, 15, 20, 25]

_cal_printed = False

# 运行时状态：当前使用的延迟
STATE = {"lead": LEAD_INIT, "samples": 0}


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


def fit_velocity(track):
    """
    只看「当前这一段」：一旦发现某两帧位移方向相反，就丢掉反向之前的样本，
    只用反向之后的帧做线性回归。避免在判定条两端把 +v 和 -v 平均成 0。
    """
    pts = list(track)
    if len(pts) < VEL_MIN_POINTS:
        return None

    start = 0
    for i in range(len(pts) - 1, 1, -1):
        d1 = pts[i][1] - pts[i - 1][1]
        d0 = pts[i - 1][1] - pts[i - 2][1]
        if d0 != 0 and d1 != 0 and (d1 > 0) != (d0 > 0):
            start = i
            break

    seg = pts[start:]
    if len(seg) < VEL_MIN_POINTS:
        return None
    if seg[-1][0] - seg[0][0] < VEL_MIN_SPAN:
        return None

    ts = [p[0] for p in seg]
    xs = [p[1] for p in seg]
    n = len(ts)
    mt = sum(ts) / n
    mx = sum(xs) / n
    num = sum((a - mt) * (b - mx) for a, b in zip(ts, xs))
    den = sum((a - mt) ** 2 for a in ts)
    if den <= 0:
        return None
    v = num / den
    return max(-1500.0, min(1500.0, v))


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


def measure_lead(pointer_y, t_click):
    """点完之后盯一段时间，看判定条多久消失，用来修正延迟。"""
    limit = t_click + 0.6
    while time.perf_counter() < limit and not stop_event.is_set():
        if not find_x_ranges_on_line(pointer_y, "#464762", 0):
            dt_hit = time.perf_counter() - t_click
            old = STATE["lead"]
            new = old * (1 - LEAD_ALPHA) + dt_hit * LEAD_ALPHA
            STATE["lead"] = max(LEAD_MIN, min(LEAD_MAX, new))
            STATE["samples"] += 1
            if STATE["samples"] <= 3 or STATE["samples"] % 5 == 0:
                print(f"延迟样本 {dt_hit*1000:.0f}ms → lead {old*1000:.0f}→{STATE['lead']*1000:.0f}ms")
            return


def main():
    global _cal_printed
    Bad = False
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
        UnCatch = True

        track = deque(maxlen=VEL_MAX_FRAMES)

        while UnCatch:
            position = find_x_ranges_on_line(pointer_y, "#464762", 0)
            if stop_event.is_set():
                break
            if not position:
                continue

            now = time.perf_counter()
            px = (position[0][0] + position[0][1]) / 2
            track.append((now, px))

            v = fit_velocity(track)
            if v is None:
                continue

            pred = px + v * STATE["lead"]

            clicked = False
            for a, b in ranges:
                margin = min(6, max(0, (b - a) // 4))
                lo, hi = a + margin, b - margin
                if lo <= pred <= hi:
                    t_click = time.perf_counter()
                    pyautogui.click(button="right")
                    print("67676767")
                    measure_lead(pointer_y, t_click)
                    clicked = True
                    break

            if clicked:
                UnCatch = False
                break
        print("finish")


threading.Thread(target=esc_watcher, daemon=True).start()

while True:
    while not keyboard.is_pressed('f4'):
        time.sleep(0.1)
    stop_event.clear()
    time.sleep(1)
    print("main")
    main()
