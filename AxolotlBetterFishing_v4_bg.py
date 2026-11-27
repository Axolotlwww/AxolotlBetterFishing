# -*- coding: utf-8 -*-
"""AxolotlBetterFishing v4-bg —— 后台版（切到别的窗口也能跑）

基于 v4，只换「眼睛」和「手」：
  眼睛：不用 mss 抓桌面，改成 PrintWindow 抓游戏窗口自己的表面。
        实测被遮挡时依然是实时的（1 秒内 4.7% 像素在变），0.8ms/帧。
  手  ：不用 pyautogui 点光标，改成 PostMessage 往窗口发右键消息。
        实测游戏在后台时能收到，鱼竿会正常抛出去。

所以：游戏可以放一边、被别的窗口盖住、你去干别的，脚本照跑。
前提：游戏必须是「窗口化/无边框窗口」，不能最小化。

坐标说明：所有检测坐标都变成「窗口客户区坐标」（左上角是游戏画面左上角），
和之前全屏时的坐标略有不同，标定会自己找判定条的行。

依赖：pip install numpy opencv-python keyboard oclock pillow
"""

import ctypes
import ctypes.wintypes as wt
import threading
import time

import keyboard
import numpy as np
import tkinter as tk
from collections import deque
from oclock import Timer

try:
    import cv2
except ImportError:
    cv2 = None

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
user32.SetProcessDPIAware()

PW_RENDERFULLCONTENT = 0x0002
WM_MOUSEMOVE = 0x0200
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
MK_RBUTTON = 0x0002
VK_F = 0x46
SRCCOPY = 0x00CC0020
BLACKNESS = 0x00000042

ROW_TTL = 0.005
CLICK_LEAD = 0.16
VEL_FRAMES = 5
VEL_MIN_SPAN = 0.05
BITE_DROP = 25

# 客户区高度变成 1017 后，判定条整体上移，搜索带跟着放宽
CAL_TOP = 450
CAL_HEIGHT = 260

CLICK_HOLD = 0.06          # 右键按住时长，必须跨过一个 50ms 的 tick

stop_event = threading.Event()
que = deque(maxlen=50)
ticks = [5, 10, 15, 20, 25]

_cal_printed = False


# ------------------------- 找游戏窗口 -------------------------
def find_game_window():
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        cbuf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cbuf, 256)
        if "GLFW" in cbuf.value.upper():
            rect = wt.RECT()
            user32.GetClientRect(hwnd, ctypes.byref(rect))
            found.append((rect.right * rect.bottom, hwnd))
        return True

    user32.EnumWindows(cb, 0)
    if not found:
        return None
    found.sort(reverse=True)
    return found[0][1]


# ------------------------- 窗口抓屏 -------------------------
class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD), ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD), ("biClrImportant", wt.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]


class WindowGrabber:
    def __init__(self, hwnd):
        self.hwnd = hwnd

        cr = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(cr))
        self.cw, self.ch = cr.right, cr.bottom

        wr = wt.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(wr))
        self.ww, self.wh = wr.right - wr.left, wr.bottom - wr.top

        pt = wt.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        self.screen_x, self.screen_y = pt.x, pt.y
        self.ox = pt.x - wr.left
        self.oy = pt.y - wr.top

        self.hdc = user32.GetDC(hwnd)
        self.memdc = gdi32.CreateCompatibleDC(self.hdc)
        # 有些最大化窗口边框会跑到屏幕外，窗口矩形比客户区还小，
        # 这里按两者并集开画布，保证客户区永远放得下。
        self.bw = max(self.ww, self.ox + self.cw)
        self.bh = max(self.wh, self.oy + self.ch)
        self.bmp = gdi32.CreateCompatibleBitmap(self.hdc, self.bw, self.bh)
        gdi32.SelectObject(self.memdc, self.bmp)

        self.bmi = BITMAPINFO()
        self.bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        self.bmi.bmiHeader.biWidth = self.bw
        self.bmi.bmiHeader.biHeight = -self.bh
        self.bmi.bmiHeader.biPlanes = 1
        self.bmi.bmiHeader.biBitCount = 32
        self.bmi.bmiHeader.biCompression = 0
        self.buf = ctypes.create_string_buffer(self.bw * self.bh * 4)

        self._frame = None
        self._t = 0.0

    def _capture(self):
        # 先把位图刷黑，这样 PrintWindow 若什么都没画，下面能识别出来，
        # 不会把上一帧的旧画面当成本帧。
        gdi32.PatBlt(self.memdc, 0, 0, self.bw, self.bh, BLACKNESS)

        # 1) 先试 PrintWindow：窗口被别的窗口盖住时，DWM 会给它留一份
        #    重定向表面，这时能拿到实时画面。
        ok = user32.PrintWindow(self.hwnd, self.memdc, PW_RENDERFULLCONTENT)
        gdi32.GetDIBits(self.memdc, self.bmp, 0, self.bh, self.buf,
                        ctypes.byref(self.bmi), 0)
        arr = np.frombuffer(self.buf, dtype=np.uint8).reshape(
            self.bh, self.bw, 4)
        client = arr[self.oy:self.oy + self.ch, self.ox:self.ox + self.cw]

        if ok and client[::37, ::37, 0].max() > 5:
            return client

        # 2) 窗口可见（没有被遮挡）时 PrintWindow 反而常返回全黑，
        #    这时直接 BitBlt 抓窗口 DC 的客户区。
        gdi32.BitBlt(self.memdc, 0, 0, self.cw, self.ch,
                     self.hdc, 0, 0, SRCCOPY)
        gdi32.GetDIBits(self.memdc, self.bmp, 0, self.bh, self.buf,
                        ctypes.byref(self.bmi), 0)
        arr = np.frombuffer(self.buf, dtype=np.uint8).reshape(
            self.bh, self.bw, 4)
        return arr[0:self.ch, 0:self.cw]

    def grab(self, region, ttl=0.0):
        now = time.perf_counter()
        if self._frame is None or now - self._t > ttl:
            self._frame = self._capture()
            self._t = now

        x, y, w, h = region
        y = max(0, min(self.ch - 1, y))
        x = max(0, min(self.cw - 1, x))
        w = max(1, min(w, self.cw - x))
        h = max(1, min(h, self.ch - y))

        # _capture() 返回的已经是裁剪好的客户区，这里直接用客户区坐标切
        sub = self._frame[y:y + h, x:x + w]
        return np.ascontiguousarray(sub[:, :, 2::-1])   # BGRA -> RGB


GRAB = None
HWND = None


# ------------------------- 后台输入 -------------------------
def post_right_click(x=None, y=None):
    if x is None:
        x, y = GRAB.cw // 2, GRAB.ch // 2
    lparam = (y << 16) | (x & 0xFFFF)
    user32.PostMessageW(HWND, WM_MOUSEMOVE, 0, lparam)
    time.sleep(0.01)
    user32.PostMessageW(HWND, WM_RBUTTONDOWN, MK_RBUTTON, lparam)
    time.sleep(CLICK_HOLD)
    user32.PostMessageW(HWND, WM_RBUTTONUP, 0, lparam)


def post_key_f():
    user32.PostMessageW(HWND, WM_KEYDOWN, VK_F, 0x00000001)
    time.sleep(CLICK_HOLD)
    user32.PostMessageW(HWND, WM_KEYUP, VK_F, 0xC0000001)


# ------------------------- 通用工具 -------------------------
def esc_watcher():
    """Ctrl+Esc 才退出；单按 Esc 不再触发。"""
    pressed = False
    while True:
        combo = keyboard.is_pressed('ctrl') and keyboard.is_pressed('esc')
        if combo and not pressed:
            stop_event.set()
            print("Ctrl+ESC 按下，退出循环")
        pressed = combo
        time.sleep(0.05)


def sleep(sec):
    end = time.perf_counter() + sec
    while not stop_event.is_set():
        remain = end - time.perf_counter()
        if remain <= 0:
            return
        time.sleep(min(0.05, remain))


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
    if y_coord < 0 or y_coord >= GRAB.ch:
        return []
    target_rgb = _parse_color(hex_color)
    img = GRAB.grab((0, y_coord, GRAB.cw, 1), ttl=ROW_TTL)
    mask = _mask(img, target_rgb, tolerance)
    return _ranges(mask.any(axis=0))


def find_pixels_by_rect(rect, color_hex, tolerance=0, return_absolute=True):
    x, y, width, height = rect
    if width <= 0 or height <= 0:
        raise ValueError("width 和 height 必须大于 0")

    target_color = _parse_color(color_hex)
    img = GRAB.grab((x, y, width, height))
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
        img = GRAB.grab((0, CAL_TOP, GRAB.cw, CAL_HEIGHT))
        target_rows = _mask(img, (0x34, 0xF2, 0x50), tol).sum(axis=1)
        pointer_rows = _mask(img, (0x46, 0x47, 0x62), tol).sum(axis=1)

        if target_rows.any() and pointer_rows.any():
            return (CAL_TOP + int(target_rows.argmax()),
                    CAL_TOP + int(pointer_rows.argmax()))
        time.sleep(0.05)
    return None


def fit_velocity(track):
    if len(track) < VEL_FRAMES:
        return None
    ts = [p[0] for p in track]
    xs = [p[1] for p in track]
    if ts[-1] - ts[0] < VEL_MIN_SPAN:
        return None
    n = len(ts)
    mt = sum(ts) / n
    mx = sum(xs) / n
    num = sum((a - mt) * (b - mx) for a, b in zip(ts, xs))
    den = sum((a - mt) ** 2 for a in ts)
    if den <= 0:
        return None
    v = num / den
    return max(-1500.0, min(1500.0, v))


root = None
overlay = None
canvas = None


def init_overlay():
    global root, overlay, canvas
    root = tk.Tk()
    root.withdraw()
    overlay = tk.Toplevel(root)
    overlay.overrideredirect(True)
    overlay.attributes('-topmost', True)
    overlay.attributes('-transparentcolor', 'white')
    canvas = tk.Canvas(overlay, width=20, height=20, bg='white',
                       highlightthickness=0)
    canvas.pack()
    canvas.create_oval(5, 5, 15, 15, fill='red', outline='red')


_dot_last = [0.0, None]


def update_point(x, y):
    """客户区坐标 -> 屏幕坐标，红点才不会跑偏。"""
    if overlay is None:
        return
    x, y = int(x), int(y)
    now = time.perf_counter()
    if now - _dot_last[0] < 0.1:
        return
    if _dot_last[1] is not None:
        if abs(x - _dot_last[1][0]) <= 2 and abs(y - _dot_last[1][1]) <= 2:
            return
    _dot_last[0] = now
    _dot_last[1] = (x, y)
    overlay.geometry(f"+{GRAB.screen_x + x - 10}+{GRAB.screen_y + y - 10}")
    overlay.update_idletasks()


def main():
    global _cal_printed
    Bad = False
    while not stop_event.is_set():
        Bad = False
        sleep(2)
        post_right_click()
        sleep(3)

        que.clear()
        diff = 0

        rect = (650, 240, 620, 500)
        wait = 0
        timer = Timer(interval=0.02)

        while True:
            pixels = find_pixels_by_rect(rect, "#000000", tolerance=2)
            point = [GRAB.cw, GRAB.ch]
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
                post_right_click()
                break

            if stop_event.is_set():
                break

            if wait >= 45:
                print("oh no!")
                post_key_f()
                sleep(1)
                post_key_f()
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

        track = deque(maxlen=VEL_FRAMES)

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

            pred = px + v * CLICK_LEAD

            clicked = False
            for a, b in ranges:
                margin = min(6, max(0, (b - a) // 4))
                lo, hi = a + margin, b - margin
                if lo <= pred <= hi:
                    post_right_click()
                    print("67676767")
                    clicked = True
                    break

            if clicked:
                UnCatch = False
                break
        print("finish")


def init():
    global GRAB, HWND
    HWND = find_game_window()
    if HWND is None:
        print("没找到 GLFW 窗口，确认游戏已经开成窗口化/无边框。")
        return False
    GRAB = WindowGrabber(HWND)
    print(f"窗口 0x{HWND:08X}  客户区 {GRAB.cw}x{GRAB.ch}  "
          f"屏幕位置 ({GRAB.screen_x},{GRAB.screen_y})")
    if GRAB.ch < 300:
        print("客户区太小，游戏可能被最小化了。")
        return False
    return True


def run():
    threading.Thread(target=esc_watcher, daemon=True).start()
    init_overlay()
    print("F4+1 开始，Ctrl+Esc 退出")
    while True:
        while not (keyboard.is_pressed('f4') and keyboard.is_pressed('1')):
            time.sleep(0.1)
        # 等按键松开，避免刚结束就立刻又启动
        while keyboard.is_pressed('f4') or keyboard.is_pressed('1'):
            time.sleep(0.05)
        stop_event.clear()
        if not init():
            time.sleep(2)
            continue
        print("main")
        main()


if __name__ == "__main__":
    run()
