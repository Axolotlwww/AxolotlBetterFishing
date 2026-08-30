import pyautogui
import time
import keyboard
import threading
import sys
import cv2
import numpy as np
from PIL import ImageGrab
from collections import deque
import tkinter as tk

scr_w, scr_h = pyautogui.size()
print(f"屏幕分辨率: {scr_w} x {scr_h}")

exit_flag = False

que = deque(maxlen=50)
ticks=[5,10,15,20,25]

def locate(template_path, confidence=0.8, screen=None):
    """
    在屏幕（或给定图像）中查找模板位置，支持透明 PNG 掩码和模糊匹配。

    参数：
        template_path: 模板图片路径（最好带 Alpha 通道）
        confidence: 匹配置信度阈值（0~1），达到或超过此值才算找到
        screen: 可选，numpy 数组（BGR 格式），若为 None 则自动	截取当前屏幕

    返回：
        如果找到：返回左上角坐标 (left, top)          # 文档未改，但实际返回中央坐标
        如果未找到：返回 False
    """
    # 读取模板（保留 Alpha 通道）
    template = cv2.imread(template_path, cv2.IMREAD_UNCHANGED)
    if template is None:
        raise FileNotFoundError(f"无法读取模板图片: {template_path}")

    # 分离 BGR 和 Alpha 通道
    if template.ndim == 3 and template.shape[2] == 4:
        template_bgr = template[:, :, :3]
        mask = template[:, :, 3]          # Alpha 通道直接作为掩码
    else:
        template_bgr = template
        mask = None

    # 获取屏幕图像（如果未提供）
    if screen is None:
        # 截取整个屏幕，PIL 返回 RGB，转换为 BGR
        pil_img = ImageGrab.grab()
        screen = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 执行模板匹配，使用带掩码的归一化相关系数方法
    result = cv2.matchTemplate(screen, template_bgr, cv2.TM_CCOEFF_NORMED, mask=mask)

    # 获取最大匹配值及位置
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    if max_val >= confidence:
        # ---- 改动处：计算中央坐标并返回 ----
        left, top = max_loc
        h, w = template_bgr.shape[:2]          # 获取模板高度和宽度
        center_x = left + w // 2
        center_y = top + h // 2
        return (center_x, center_y)
        # ------------------------------------
    else:
        return False
    
def esc_watcher():
    global exit_flag
    while not exit_flag:
        if keyboard.is_pressed('esc'):
            exit_flag = True
            print("ESC 按下，退出循环")
            break
        time.sleep(0.05)


def find_x_ranges_on_line(y_coord=1240, hex_color="#34f250", tolerance=0):
    """
    检测屏幕上指定y坐标这一行所有颜色等于hex_color的像素，并聚合为X轴连续范围。
    
    :param y_coord: 要扫描的屏幕Y坐标
    :param hex_color: 目标颜色（十六进制格式）
    :param tolerance: 颜色容差（0-255）
    :return: 包含X轴范围元组的列表 [(x_start, x_end), ...]
    """
    # 获取屏幕尺寸
    screen_width, screen_height = pyautogui.size()
    if y_coord < 0 or y_coord >= screen_height:
        return []

    # 颜色转换
    hex_color = hex_color.lstrip('#')
    target_rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    # 截取单行像素
    screenshot = pyautogui.screenshot(region=(0, y_coord, screen_width, 1))
    img_array = np.array(screenshot)

    # 寻找匹配颜色的像素
    diff = np.abs(img_array[:, :, :3].astype(int) - np.array(target_rgb))
    if tolerance > 0:
        mask = np.sum(diff, axis=2) <= tolerance * 3
    else:
        mask = (diff[:, :, 0] == 0) & (diff[:, :, 1] == 0) & (diff[:, :, 2] == 0)
        
    _, x_indices = np.where(mask)
    
    # 如果没有找到任何像素，返回空列表
    if len(x_indices) == 0:
        return []

    # 排序并去重
    x_indices = sorted(list(set(x_indices)))
    
    # 将连续的X坐标合并为范围元组
    ranges = []
    start_x = end_x = x_indices[0]
    
    for x in x_indices[1:]:
        if x == end_x + 1:
            end_x = x  # 连续，扩展当前范围
        else:
            ranges.append((start_x, end_x)) # 不连续，记录上一个范围
            start_x = end_x = x             # 开始新的范围
    ranges.append((start_x, end_x))         # 记录最后一个范围
    
    return ranges

def capture_screen_region(left, top, width, height):
    """
    截取屏幕指定矩形区域的图像，并返回 BGR 格式的 numpy 数组。
    
    参数：
        left:   区域左上角 X 坐标（屏幕像素）
        top:    区域左上角 Y 坐标（屏幕像素）
        width:  区域宽度（像素）
        height: 区域高度（像素）
    
    返回：
        numpy.ndarray，格式为 BGR，可直接作为 locate() 的 screen 参数。
    
    注意：
        - 坐标原点为屏幕左上角 (0,0)
        - 若矩形超出屏幕边界，PIL 会自动裁剪到屏幕实际范围
    """
    # PIL 的 grab 使用 (left, top, right, bottom) 格式
    bbox = (left, top, left + width, top + height)
    pil_img = ImageGrab.grab(bbox=bbox)  # 返回 RGB 格式的 PIL Image
    # 转为 numpy 数组并转为 BGR
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return img_bgr

def find_pixels_by_rect(rect, color_hex, tolerance=0, return_absolute=True):
    """
    截取屏幕指定矩形区域（由左上角顶点和长宽定义），返回所有匹配指定颜色的像素坐标。

    参数:
        rect: (x, y, width, height) 元组，表示矩形左上角屏幕坐标和宽高
        color_hex: 目标颜色，十六进制字符串，格式如 "#RRGGBB"（也支持 "RRGGBB"）
        tolerance: 每个颜色通道允许的误差值（0-255），默认为 0 表示精确匹配
        return_absolute: True 返回屏幕绝对坐标，False 返回相对于矩形左上角的坐标

    返回:
        list of (x, y) 坐标元组
    """
    x, y, width, height = rect
    if width <= 0 or height <= 0:
        raise ValueError("width 和 height 必须大于 0")

    # 解析十六进制颜色
    hex_str = color_hex.lstrip('#')
    if len(hex_str) != 6:
        raise ValueError("color_hex 必须是 '#RRGGBB' 或 'RRGGBB' 格式")
    try:
        target_color = tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))
    except ValueError:
        raise ValueError("color_hex 包含无效的十六进制字符")

    # 计算矩形右下角坐标
    left, top = x, y
    right, bottom = x + width, y + height

    # 截取屏幕指定区域
    img = ImageGrab.grab(bbox=(left, top, right, bottom))
    img = img.convert('RGB')
    w, h = img.size

    pixels = img.load()
    matches = []

    tr, tg, tb = target_color

    for py in range(h):
        for px in range(w):
            r, g, b = pixels[px, py]
            if (abs(r - tr) <= tolerance and
                abs(g - tg) <= tolerance and
                abs(b - tb) <= tolerance):
                if return_absolute:
                    matches.append((left + px, top + py))
                else:
                    matches.append((px, py))
    return matches

root = tk.Tk()
root.withdraw()
overlay = tk.Toplevel(root)
overlay.overrideredirect(True)
overlay.attributes('-topmost', True)
overlay.attributes('-transparentcolor', 'white')  # Windows下透明
canvas = tk.Canvas(overlay, width=20, height=20, bg='white', highlightthickness=0)
canvas.pack()
canvas.create_oval(5, 5, 15, 15, fill='red', outline='red')

def update_point(x, y):
    overlay.geometry(f"+{x-10}+{y-10}")
    overlay.update_idletasks()

def main():
    threading.Thread(target=esc_watcher, daemon=True).start()
    while not exit_flag:
        time.sleep(2)
        pyautogui.click(button="right")
        time.sleep(1)
        
        que.clear()
        diff=0
        
        rect = (650, 240, 620, 500)
        while True:
            pixels = find_pixels_by_rect(rect, "#000000", tolerance=2)
            point=[1920,1080]
            for i in pixels:
                if i[0] < point[0]:
                    point = i
            print(point)
            
            update_point(point[0], point[1])
            
            que.append(point[1])
            diff=0
            for i in ticks:
                if len(que)<i+1:
                    continue
                diff=max(diff,que[-1]-que[-i])
            #print(diff)
            if diff>50:
                pyautogui.click(button="right")
                break
            
            if  keyboard.is_pressed('esc'):
                break
            root.update()
            time.sleep(0.02)
        time.sleep(1)

        ranges = find_x_ranges_on_line(610, "#34f250", 0)
        if not ranges:
            print("no fish")
            continue
        print("lets gooooo")
        UnCatch=True
        while UnCatch:
            position = find_x_ranges_on_line(615, "#464762", 0)
            if not position:
                continue
            px=(position[0][0]+position[0][1])/2
            print(px)
            for i in ranges:
                if px>i[0] and px<i[1]:
                    pyautogui.click(button="right")
                    print("67676767")
                    UnCatch=False
                    break	
            if keyboard.is_pressed('esc'):
                break
        print("finish") 
    


# 等待按下 F4 开始
while True:
    while not keyboard.is_pressed('f4'):
        time.sleep(0.1)
    exit_flag=False
    time.sleep(1)
    print("main")
    main()
