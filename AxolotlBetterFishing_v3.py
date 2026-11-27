# -*- coding: utf-8 -*-
"""AxolotlBetterFishing v3 —— 在 v2 基础上加 D（自适应标定），已去掉 F（人类化）

v2 原封不动保留；本文件是 v2 的副本 + 自适应标定。

  D. 自适应标定：不再写死 y=610/615。每钓到一次，都在字幕带里扫一遍，
     自动找出「绿色判定区」和「指针」各自像素最多的那一行，再用它去判定。
     换分辨率、改 GUI 缩放、资源包字体变了，都不用手动改坐标。

本次还调了咬钩阈值：`diff>40` → `diff>25`。
原因：v1 因为每帧要 200~300ms，实际只有 3~4Hz，`ticks` 的 5~25 帧其实
对应 1.3~8 秒，40px 是和好几秒前比出来的；现在 50Hz，同样的 ticks 只有
0.1~0.5 秒，窗口缩了一个数量级，原来能触发的小幅下顿就不够了。

其余（抓屏、ESC、红点节流、速度预测、main 结构）与 v2 完全一致。

依赖：pip install mss opencv-python numpy pyautogui keyboard oclock
热键：F4 开始，ESC 随时退出（再按 F4 重新开始）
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

# 单帧缓存时间（秒）。小游戏那个 while 没有 sleep，靠它把轮询压到 ~200Hz。
ROW_TTL = 0.005

# 延迟补偿基准：预测「点击生效时」指针会走到哪，单位秒。
CLICK_LEAD = 0.06

# ---- 咬钩判定阈值 ----
# 现在窗口是 0.1~0.5 秒，25px 大约对应“明显下顿一下”。
# 还漏小顿口就降到 18~20；开始出现“没鱼也提竿”就升到 30~32。
BITE_DROP = 25

# ---- D：自适应标定 ----
# 判定条所在的竖向搜索范围（覆盖 subtitle 区域）。全屏固定用，不用改。
CAL_TOP = 520
CAL_HEIGHT = 200

scr_w, scr_h = pyautogui.size()
print(f"屏幕分辨率: {scr_w} x {scr_h}")

# ESC 用事件通知，比每帧查键盘便宜，也不会被多个线程抢
stop_event = threading.Event()

que = deque(maxlen=50)
ticks = [5, 10, 15, 20, 25]

_cal_printed = False


def esc_watcher():
    """全程只跑这一个线程，检测 ESC 的按下沿。"""
    pressed = False
    while True:
        now = keyboard.is_pressed('esc')
        if now and not pressed:
            stop_event.set()
            print("ESC 按下，退出循环")
        pressed = now
        time.sleep(0.05)


def sleep(sec):
    """可被 ESC 立刻打断的 sleep，替代 main 里的 time.sleep。"""
    end = time.perf_counter() + sec
    while not stop_event.is_set():
        remain = end - time.perf_counter()
        if remain <= 0:
            return
        time.sleep(min(0.05, remain))


# ------------------------- 抓屏（原来的慢点都在这） -------------------------
class _Grabber:
    def __init__(self):
        if mss is None:
            self.sct = None
        else:
            # 新版 mss 用 mss.MSS()，旧版只有 mss.mss()，兼容两者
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
            img = np.ascontiguousarray(np.asarray(raw)[:, :, 2::-1])  # BGRA -> RGB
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
    """整块颜色掩码，向量化，替代原来的逐像素 Python 循环。"""
    if cv2 is not None:
        lo = np.array([max(0, c - tolerance) for c in rgb], np.uint8)
        hi = np.array([min(255, c + tolerance) for c in rgb], np.uint8)
        return cv2.inRange(img, lo, hi) > 0
    diff = np.abs(img.astype(np.int16) - np.array(rgb, np.int16))
    return np.all(diff <= tolerance, axis=2)


def _ranges(mask1d):
    """连续的 True 合并成 [(start, end), ...]。"""
    idx = np.flatnonzero(mask1d)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cut + 1]]
    ends = np.r_[idx[cut], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def find_x_ranges_on_line(y_coord=1240, hex_color="#34f250", tolerance=0):
    """
    检测屏幕指定 y 这一行所有颜色等于 hex_color 的像素，并聚合为 X 轴连续范围。

    返回：[(x_start, x_end), ...]（屏幕绝对坐标）
    """
    if y_coord < 0 or y_coord >= scr_h:
        return []

    target_rgb = _parse_color(hex_color)
    img = _grabber.grab((0, y_coord, scr_w, 1), ttl=ROW_TTL)
    mask = _mask(img, target_rgb, tolerance)
    return _ranges(mask.any(axis=0))


def capture_screen_region(left, top, width, height):
    """截取屏幕指定矩形区域，返回 BGR 格式的 numpy 数组。"""
    img_rgb = _grabber.grab((left, top, width, height))
    if cv2 is None:
        return img_rgb[:, :, ::-1].copy()
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


def find_pixels_by_rect(rect, color_hex, tolerance=0, return_absolute=True):
    """截取屏幕指定矩形区域，返回所有匹配指定颜色的像素坐标（list of (x, y)）。"""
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


# ------------------------- D：自适应标定 -------------------------
def calibrate_bar(retries=6):
    """
    在字幕带里找判定条和指针各自所在的 y。

    做法：一次抓整条带子（1920x200，约 2ms），分别统计绿色、指针色
    每一行有多少像素；像素最多的那一行就是它们的主行。
    找不到就 50ms 后重试，重试用完后放宽颜色容差再试两次。

    返回 (target_y, pointer_y)，失败返回 None。
    """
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


root = tk.Tk()
root.withdraw()
overlay = tk.Toplevel(root)
overlay.overrideredirect(True)
overlay.attributes('-topmost', True)
overlay.attributes('-transparentcolor', 'white')  # Windows下透明
canvas = tk.Canvas(overlay, width=20, height=20, bg='white', highlightthickness=0)
canvas.pack()
canvas.create_oval(5, 5, 15, 15, fill='red', outline='red')

# 红点的节流状态：[上次更新时间, 上次坐标]
_dot_last = [0.0, None]


def update_point(x, y):
    """10Hz 限频；位移不超过 2px 就不挪窗。"""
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


def main():
    global _cal_printed
    Bad=False
    while not stop_event.is_set():
        Bad=False
        sleep(2)
        pyautogui.click(button="right")
        sleep(3)

        que.clear()
        diff=0

        rect = (650, 240, 620, 500)
        wait=0
        timer = Timer(interval=0.02)

        while True:
            pixels = find_pixels_by_rect(rect, "#000000", tolerance=2)
            point=[1920,1080]
            for i in pixels:
                if i[0] < point[0]:
                    point = i

            update_point(point[0], point[1])

            que.append(point[1])
            diff=0
            for i in ticks:
                if len(que)<i+1:
                    continue
                diff=max(diff,que[-1]-que[-i])
            #print(diff)
            if diff>BITE_DROP:
                pyautogui.click(button="right")
                break

            if stop_event.is_set():
                break

            if wait>=45:
                print("oh no!")
                pyautogui.press("f")
                sleep(1)
                pyautogui.press("f")
                sleep(1)
                Bad=True
                break

            wait+=0.02
            #print(wait)
            root.update()
            timer.checkpt()

        if Bad:
            continue

        sleep(1)

        # D：每局现标定一次，不写死行号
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
        UnCatch=True

        # 指针的「去重采样」：服务端 20Hz 更新，本地 200Hz 采样会读到一长串
        # 相同值，只记录位置真正变化的那几帧，估出来的速度才是真的。
        track = deque(maxlen=6)

        while UnCatch:
            position = find_x_ranges_on_line(pointer_y, "#464762", 0)
            if stop_event.is_set():
                break
            if not position:
                continue
            now = time.perf_counter()
            px=(position[0][0]+position[0][1])/2
            if not track or abs(px - track[-1][1]) > 0.5:
                track.append((now, px))

            # 延迟补偿：预测点击真正生效时指针的位置
            pred = px
            if len(track) >= 2:
                (t0, x0), (t1, x1) = track[-2], track[-1]
                dt = t1 - t0
                if dt > 0.02 and now - t1 < 0.15:
                    v = (x1 - x0) / dt
                    v = max(-2000.0, min(2000.0, v))
                    pred = px + v * CLICK_LEAD

            for i in ranges:
                if i[0] <= pred <= i[1]:
                    pyautogui.click(button="right")
                    print("67676767")
                    UnCatch=False
                    break
            if stop_event.is_set():
                break
        print("finish")



# ESC 监听线程全程只启动这一次
threading.Thread(target=esc_watcher, daemon=True).start()

# 等待按下 F4 开始
while True:
    while not keyboard.is_pressed('f4'):
        time.sleep(0.1)
    stop_event.clear()
    time.sleep(1)
    print("main")
    main()
