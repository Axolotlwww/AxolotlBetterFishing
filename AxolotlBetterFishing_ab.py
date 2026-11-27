# -*- coding: utf-8 -*-
"""AxolotlBetterFishing v5-ab —— 延迟 A/B 实验版（自动判定成功/失败）

目的：前面那个 0.16 是从「点击→判定条消失」推出来的上界，没有验证过。
这一版每局随机一个提前量，点完自动读屏幕上的结果标题：
    成功 = 绿色大字 (#55FF55)
    失败 = 红色大字 (#FF5555)
把每局结果写进 ab_results.csv，跑完就能统计出每一档 lead 的真实命中率。

后台抓取/后台点击沿用 v4-bg。
依赖：pip install numpy opencv-python keyboard oclock pillow
"""

import csv
import os
import random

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

ROW_TTL = 0.008            # 后台抓取很快，稍微压一下轮询频率省 CPU

# 要对比的提前量（秒）。范围放宽到 0~320ms，用来找“开始崩”的拐点。
# 每局随机取一个，块内打乱，保证各档样本均衡。
LEADS = [0.00, 0.08, 0.16, 0.24, 0.32]

# 结果标题的颜色（Minecraft 的绿/红）
SUCCESS_RGB = (0x55, 0xFF, 0x55)
FAIL_RGB = (0xFF, 0x55, 0x55)
COLOR_TOL = 12
RESULT_MIN_PIXELS = 2000   # 实测标题约 1 万像素，低于这个数当作没看到
RESULT_WINDOW = 1.8        # 点击后观察多久

FALLBACK_SECONDS = 12.0    # 这么久还没触发点击，就退回“看到就点”

# 速度回归：窗口帧数 / 最少点数 / 最小时间跨度
VEL_MAX_FRAMES = 8
VEL_MIN_POINTS = 3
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

# 实验结果：每条 (lead, px, v, pred, width, result)
RESULTS = []
_lead_queue = []
_log_path = None


def next_lead():
    global _lead_queue
    if not _lead_queue:
        _lead_queue = LEADS[:]
        random.shuffle(_lead_queue)
    return _lead_queue.pop()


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


def enum_glfw_windows():
    """列出所有可见的 Minecraft(GLFW) 窗口：[(hwnd, pid, 宽, 高), ...]"""
    out = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        cbuf = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cbuf, 256)
        if "GLFW" not in cbuf.value.upper():
            return True
        cr = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(cr))
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        out.append((hwnd, pid.value, cr.right, cr.bottom))
        return True

    user32.EnumWindows(cb, 0)
    return out


def _usable(w):
    return w[2] >= 300 and w[3] >= 300


def select_client():
    """列出所有客户端、各抓一张缩略图，让用户输入序号选择。"""
    wins = enum_glfw_windows()
    if not wins:
        print("没找到 Minecraft 窗口（GLFW），确认游戏已开成窗口化。")
        return None

    usable = [w for w in wins if _usable(w)]
    if len(wins) == 1 and usable:
        hwnd, pid, w, h = wins[0]
        print(f"只检测到一个客户端：pid={pid} 客户区 {w}x{h}")
        return hwnd
    if not usable:
        print("检测到的客户端都已最小化，请先还原要跑脚本的那个窗口。")
        return None

    from PIL import Image
    base = os.path.dirname(os.path.abspath(__file__))
    thumb_dir = os.path.join(base, "client_thumbs")
    os.makedirs(thumb_dir, exist_ok=True)

    print("\n检测到多个客户端，请选择要跑脚本的那个：")
    for i, (hwnd, pid, w, h) in enumerate(wins, 1):
        if not _usable((hwnd, pid, w, h)):
            print(f"  [{i}] pid={pid}  (已最小化，不可用)")
            continue
        path = os.path.join(thumb_dir, f"client_{i}.png")
        try:
            tmp = WindowGrabber(hwnd)
            img = tmp.grab((0, 0, tmp.cw, tmp.ch))
            thumb = Image.fromarray(img)
            thumb.thumbnail((480, 480))
            thumb.save(path)
            print(f"  [{i}] pid={pid}  客户区 {w}x{h}  缩略图 {path}")
        except Exception as e:
            print(f"  [{i}] pid={pid}  客户区 {w}x{h}  (截图失败: {e})")

    try:
        os.startfile(thumb_dir)
    except Exception:
        pass

    while True:
        s = input("请输入序号: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(wins):
            hwnd, pid, w, h = wins[int(s) - 1]
            if not _usable((hwnd, pid, w, h)):
                print("这个客户端已最小化，先还原它再选。")
                continue
            print(f"已选择 [{s}] pid={pid}")
            return hwnd
        print("输入无效，请重新输入。")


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
    """返回『按下』消息发出的时刻，用来量延迟（不把 60ms 的按住算进去）。"""
    if x is None:
        x, y = GRAB.cw // 2, GRAB.ch // 2
    lparam = (y << 16) | (x & 0xFFFF)
    user32.PostMessageW(HWND, WM_MOUSEMOVE, 0, lparam)
    time.sleep(0.01)
    t_down = time.perf_counter()
    user32.PostMessageW(HWND, WM_RBUTTONDOWN, MK_RBUTTON, lparam)
    time.sleep(CLICK_HOLD)
    user32.PostMessageW(HWND, WM_RBUTTONUP, 0, lparam)
    return t_down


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


def read_title_colors():
    """统计标题区域里绿色/红色像素数。标题在屏幕中间偏上，避开小地图和 HUD。"""
    x = int(0.15 * GRAB.cw)
    w = int(0.60 * GRAB.cw)
    y = int(0.30 * GRAB.ch)
    h = int(0.20 * GRAB.ch)
    img = GRAB.grab((x, y, w, h))
    green = int(_mask(img, SUCCESS_RGB, COLOR_TOL).sum())
    red = int(_mask(img, FAIL_RGB, COLOR_TOL).sum())
    return green, red


def detect_result():
    """点击后盯 1.8 秒，返回 1=成功 / 0=失败 / -1=没看到结果。"""
    best_g = best_r = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < RESULT_WINDOW and not stop_event.is_set():
        g, r = read_title_colors()
        best_g = max(best_g, g)
        best_r = max(best_r, r)
        time.sleep(0.10)

    if best_g >= RESULT_MIN_PIXELS and best_g > best_r:
        return 1, best_g, best_r
    if best_r >= RESULT_MIN_PIXELS and best_r > best_g:
        return 0, best_g, best_r
    return -1, best_g, best_r


def log_result(lead, px, v, pred, width, result, g, r, forced=0):
    RESULTS.append((lead, px, v, pred, width, result, forced))
    if _log_path:
        with open(_log_path, "a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([
                int(time.time()), f"{lead:.3f}", round(px, 1),
                round(v, 1), round(pred, 1), width, result, g, r, forced,
            ])
    tag = {1: "成功", 0: "失败", -1: "未知"}[result]
    extra = "  (兜底点击，不计入该档)" if forced else ""
    print(f"  lead={lead*1000:>3.0f}ms v={v:>6.0f}px/s 绿={g} 红={r} → {tag}{extra}")


def print_summary():
    if not RESULTS:
        return
    print("\n  lead      局数  成功  成功率")
    for lead in sorted(set(r[0] for r in RESULTS)):
        rows = [r for r in RESULTS if r[0] == lead and not r[6]]
        known = [r for r in rows if r[5] != -1]
        ok = sum(1 for r in known if r[5] == 1)
        rate = ok / len(known) * 100 if known else 0
        print(f"  {lead*1000:>5.0f}ms  {len(known):>4}  {ok:>4}  {rate:>5.1f}%")
    print()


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

        lead = next_lead()
        track = deque(maxlen=VEL_MAX_FRAMES)
        t_start = time.perf_counter()
        hit = None          # (px, v, pred, width, forced)

        while UnCatch:
            position = find_x_ranges_on_line(pointer_y, "#464762", 0)
            if stop_event.is_set():
                break
            if not position:
                continue

            now = time.perf_counter()
            px = (position[0][0] + position[0][1]) / 2
            # 后台抓取比游戏渲染快，同一帧会被读到好几次；
            # 只有位置真的变了才记一笔，回归才不会被重复点带偏。
            if not track or abs(px - track[-1][1]) > 0.5:
                track.append((now, px))

            v = fit_velocity(track)
            if v is None:
                continue

            pred = px + v * lead

            for a, b in ranges:
                margin = min(6, max(0, (b - a) // 4))
                lo, hi = a + margin, b - margin
                if lo <= pred <= hi:
                    hit = (px, v, pred, b - a, 0)
                    break

            # 兜底：lead 太大导致永远等不到，就退回“看到就点”，
            # 否则这一局会一直空转到超时
            if hit is None and now - t_start > FALLBACK_SECONDS:
                for a, b in ranges:
                    if a <= px <= b:
                        hit = (px, v, px, b - a, 1)
                        break

            if hit is not None:
                post_right_click()
                result, g, r = detect_result()
                log_result(lead, hit[0], hit[1], hit[2], hit[3],
                           result, g, r, hit[4])
                if len(RESULTS) % 10 == 0:
                    print_summary()
                UnCatch = False
                break
        print("finish")


def init():
    global GRAB, HWND, _log_path
    if HWND is None or not user32.IsWindow(HWND):
        print("选中的客户端窗口已经不存在了。")
        return False
    GRAB = WindowGrabber(HWND)

    base = os.path.dirname(os.path.abspath(__file__))
    _log_path = os.path.join(base, "ab_results.csv")
    if not os.path.exists(_log_path):
        with open(_log_path, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(["ts", "lead", "px", "v", "pred",
                                    "zone_width", "result", "green", "red",
                                    "forced"])

    print(f"窗口 0x{HWND:08X}  客户区 {GRAB.cw}x{GRAB.ch}  "
          f"屏幕位置 ({GRAB.screen_x},{GRAB.screen_y})")
    print(f"日志：{_log_path}")
    print(f"对照组 lead = {LEADS}")
    if GRAB.ch < 300:
        print("客户区太小，游戏可能被最小化了。")
        return False
    return True


def run():
    global HWND
    threading.Thread(target=esc_watcher, daemon=True).start()
    init_overlay()

    HWND = select_client()
    if HWND is None:
        input("没有可用客户端，按回车退出...")
        return

    print("F4+1 开始，Ctrl+Esc 退出")
    while True:
        while not (keyboard.is_pressed('f4') and keyboard.is_pressed('1')):
            time.sleep(0.1)
        # 等按键松开，避免刚结束就立刻又启动
        while keyboard.is_pressed('f4') or keyboard.is_pressed('1'):
            time.sleep(0.05)
        stop_event.clear()
        if not user32.IsWindow(HWND):
            HWND = select_client()
            if HWND is None:
                continue
        if not init():
            time.sleep(2)
            continue
        print("main")
        main()


if __name__ == "__main__":
    run()
