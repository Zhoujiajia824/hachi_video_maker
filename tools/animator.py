"""
小八动画系统 - Phase 3
实现唱歌动画、眨眼、音符粒子、Ken Burns背景效果
"""

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy import ImageClip, VideoClip


# 画布尺寸
CANVAS_W = 1080
CANVAS_H = 1920
FPS = 30


def _load_character_png(path: str, target_h: int) -> Image.Image:
    """
    加载角色 PNG 并自动去除白色/近白色背景。
    使用 flood-fill 从四边开始，只移除与边缘连通的白色区域，
    避免误伤角色内部的浅色部分。
    """
    img = Image.open(path).convert("RGBA")
    arr = np.array(img)
    h, w = arr.shape[:2]

    # 检测四角颜色，判断是否为白色背景
    corners = [arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]]
    bg_color = np.mean(corners, axis=0).astype(int)

    if np.all(bg_color >= 240):
        # 标记白色像素（RGB 均 >= 250，仅去除纯白背景）
        white = np.all(arr[:, :, :3] >= 250, axis=2)
        visited = np.zeros((h, w), dtype=bool)
        transparent = np.zeros((h, w), dtype=bool)

        # BFS flood-fill 从四条边的白色像素开始
        from collections import deque
        queue = deque()

        # 添加四条边上的白色像素作为种子
        for x in range(w):
            if white[0, x]:
                queue.append((0, x))
            if white[h-1, x]:
                queue.append((h-1, x))
        for y in range(h):
            if white[y, 0]:
                queue.append((y, 0))
            if white[y, w-1]:
                queue.append((y, w-1))

        while queue:
            cy, cx = queue.popleft()
            if visited[cy, cx]:
                continue
            if not white[cy, cx]:
                continue
            visited[cy, cx] = True
            transparent[cy, cx] = True
            # 4-邻域扩展
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and white[ny, nx]:
                    queue.append((ny, nx))

        arr[transparent, 3] = 0

    img = Image.fromarray(arr)
    new_w = int(img.width * target_h / img.height)
    img = img.resize((new_w, target_h), Image.LANCZOS)
    return img


def _rgba_clip_from_frame_fn(make_rgba_frame, duration):
    """
    从一个返回 RGBA numpy 数组的 make_frame 函数，
    创建带正确 alpha mask 的 VideoClip。
    解决 MoviePy 的 with_mask() 只创建纯色 mask 的问题。
    """
    _cache = {}

    def _get_rgba(t):
        key = round(t, 4)
        if key not in _cache:
            _cache[key] = make_rgba_frame(t)
            # 只保留最近 3 帧，防止内存膨胀
            if len(_cache) > 3:
                oldest = next(iter(_cache))
                del _cache[oldest]
        return _cache[key]

    def make_rgb(t):
        return _get_rgba(t)[:, :, :3]

    def make_mask(t):
        return _get_rgba(t)[:, :, 3].astype(float) / 255.0

    rgb_clip = VideoClip(make_rgb, duration=duration).with_fps(FPS)
    mask_clip = VideoClip(make_mask, duration=duration, is_mask=True).with_fps(FPS)
    return rgb_clip.with_mask(mask_clip)


class HachiwareAnimator:
    """小八角色动画控制器"""

    def __init__(self, canvas_w: int = CANVAS_W, canvas_h: int = CANVAS_H):
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h

    def create_sing_animation(self, img_path: str, duration: float = 30,
                              character_config: dict | None = None):
        """
        唱歌模式：呼吸 + 摇摆 + 弹跳 三层正弦动画
        character_config 可选: {"height": 0.45, "pos_x": 0.5, "pos_y": 0.55}
        """
        img_path = Path(img_path)
        if not img_path.exists():
            raise FileNotFoundError(f"角色图片不存在: {img_path}")

        cfg = character_config or {}
        char_h = int(self.canvas_h * cfg.get("height", 0.45))
        pos_x_ratio = cfg.get("pos_x", 0.5)
        pos_y_ratio = cfg.get("pos_y", 0.55)
        orig_img = _load_character_png(str(img_path), char_h)
        orig_w, orig_h = orig_img.size

        def make_rgba_frame(t):
            # ---- 跳舞/律动动画 ----

            # 1. 节拍弹跳：周期0.5秒（120BPM），大幅上下弹跳
            beat = math.sin(2 * math.pi * t / 0.5)
            bounce_y = 45 * beat  # ±45px 弹跳

            # 2. 左右摇摆：周期1.0秒，大幅左右倾斜
            sway_angle = 12 * math.sin(2 * math.pi * t / 1.0)  # ±12°
            # 左右水平位移配合倾斜
            sway_x = 60 * math.sin(2 * math.pi * t / 1.0)  # ±60px 水平移动

            # 3. 律动缩放：弹跳最高点时轻微缩小（压缩感）
            scale = 1.0 + 0.06 * beat  # ±6% 缩放，配合弹跳节奏

            # 4. 身体波浪：周期2秒，慢速大角度倾斜
            wave_angle = 8 * math.sin(2 * math.pi * t / 2.0)  # ±8° 慢波浪

            # 合成总角度
            total_angle = sway_angle + wave_angle

            img = orig_img.copy()

            # 缩放
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            if new_w > 0 and new_h > 0:
                img = img.resize((new_w, new_h), Image.LANCZOS)

            # 旋转倾斜
            img = img.rotate(-total_angle, resample=Image.BICUBIC, expand=False)

            result = np.array(img)

            # 位置 + 弹跳 + 左右摇摆
            base_y = self.canvas_h * pos_y_ratio - img.size[1] + bounce_y
            base_x = (self.canvas_w - img.size[0]) * pos_x_ratio + sway_x

            # 创建 RGBA 画布
            canvas = np.zeros((self.canvas_h, self.canvas_w, 4), dtype=np.uint8)
            rh, rw = result.shape[:2]

            src_y = max(0, -int(base_y))
            src_x = max(0, -int(base_x))
            dst_y = max(0, int(base_y))
            dst_x = max(0, int(base_x))
            ch = min(rh - src_y, self.canvas_h - dst_y)
            cw = min(rw - src_x, self.canvas_w - dst_x)

            if ch > 0 and cw > 0:
                canvas[dst_y:dst_y+ch, dst_x:dst_x+cw] = \
                    result[src_y:src_y+ch, src_x:src_x+cw]

            return canvas

        return _rgba_clip_from_frame_fn(make_rgba_frame, duration)

    def create_blink_overlay(self, main_path: str, blink_path: str,
                             duration: float = 30, character_config: dict | None = None):
        """
        眨眼动画：每3.5~5.5秒随机触发，闭眼持续0.12秒
        """
        main_path = Path(main_path)
        blink_path = Path(blink_path)
        if not blink_path.exists():
            raise FileNotFoundError(f"眨眼图片不存在: {blink_path}")

        cfg = character_config or {}
        char_h = int(self.canvas_h * cfg.get("height", 0.45))
        pos_x_ratio = cfg.get("pos_x", 0.5)
        pos_y_ratio = cfg.get("pos_y", 0.55)
        main_img = _load_character_png(str(main_path), char_h)
        blink_img = _load_character_png(str(blink_path), char_h)

        # 预计算眨眼时间点
        blink_intervals = []
        t = random.uniform(3.5, 5.5)
        while t < duration:
            blink_intervals.append((t, t + 0.12))
            t += random.uniform(3.5, 5.5)

        def make_rgba_frame(t_val):
            is_blinking = any(s <= t_val < e for s, e in blink_intervals)
            base = blink_img if is_blinking else main_img
            img = base.copy()

            # 跳舞律动（与 sing 动画一致）
            beat = math.sin(2 * math.pi * t_val / 0.5)
            bounce_y = 45 * beat
            sway_angle = 12 * math.sin(2 * math.pi * t_val / 1.0)
            sway_x = 60 * math.sin(2 * math.pi * t_val / 1.0)
            scale = 1.0 + 0.06 * beat
            wave_angle = 8 * math.sin(2 * math.pi * t_val / 2.0)
            total_angle = sway_angle + wave_angle

            new_w = int(img.width * scale)
            new_h = int(img.height * scale)
            if new_w > 0 and new_h > 0:
                img = img.resize((new_w, new_h), Image.LANCZOS)
            img = img.rotate(-total_angle, resample=Image.BICUBIC, expand=False)

            result = np.array(img)
            base_y = self.canvas_h * pos_y_ratio - img.size[1] + bounce_y
            base_x = (self.canvas_w - img.size[0]) * pos_x_ratio + sway_x

            canvas = np.zeros((self.canvas_h, self.canvas_w, 4), dtype=np.uint8)
            rh, rw = result.shape[:2]

            src_y = max(0, -int(base_y))
            src_x = max(0, -int(base_x))
            dst_y = max(0, int(base_y))
            dst_x = max(0, int(base_x))
            ch = min(rh - src_y, self.canvas_h - dst_y)
            cw = min(rw - src_x, self.canvas_w - dst_x)

            if ch > 0 and cw > 0:
                canvas[dst_y:dst_y+ch, dst_x:dst_x+cw] = \
                    result[src_y:src_y+ch, src_x:src_x+cw]

            return canvas

        return _rgba_clip_from_frame_fn(make_rgba_frame, duration)

    def create_play_animation(self, frame_paths: list[str], duration: float = 30,
                              frame_dur: float = 0.25,
                              character_config: dict | None = None):
        """
        弹琴模式：多帧循环动画。
        每帧显示 frame_dur 秒，按顺序循环切换。
        """
        cfg = character_config or {}
        char_h = int(self.canvas_h * cfg.get("height", 0.45))
        pos_x_ratio = cfg.get("pos_x", 0.5)
        pos_y_ratio = cfg.get("pos_y", 0.55)
        frame_dur = cfg.get("frame_dur", 0.4)
        frames = []
        for p in frame_paths:
            path = Path(p)
            if not path.exists():
                raise FileNotFoundError(f"帧图片不存在: {path}")
            frames.append(_load_character_png(str(path), char_h))

        n = len(frames)
        if n == 0:
            raise ValueError("frame_paths 不能为空")

        # 预计算帧切换时间点
        cycle_dur = n * frame_dur

        def make_rgba_frame(t):
            # 帧选择
            idx = int((t % cycle_dur) / frame_dur) % n
            img = frames[idx].copy()
            orig_w, orig_h = img.size

            # 轻微呼吸（幅度减半：±2%）
            scale = 1.0 + 0.02 * math.sin(2 * math.pi * t / 3.0)

            # 轻微摇摆（±2°，不加大幅度避免帧间穿帮）
            sway_angle = 2 * math.sin(2 * math.pi * t / 4.2)

            # 缩放
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            if new_w > 0 and new_h > 0:
                img = img.resize((new_w, new_h), Image.LANCZOS)

            # 旋转
            img = img.rotate(-sway_angle, resample=Image.BICUBIC, expand=False)

            result = np.array(img)

            # 位置
            base_y = self.canvas_h * pos_y_ratio - img.size[1]
            base_x = (self.canvas_w - img.size[0]) * pos_x_ratio

            canvas = np.zeros((self.canvas_h, self.canvas_w, 4), dtype=np.uint8)
            rh, rw = result.shape[:2]

            src_y = max(0, -int(base_y))
            src_x = max(0, -int(base_x))
            dst_y = max(0, int(base_y))
            dst_x = max(0, int(base_x))
            ch = min(rh - src_y, self.canvas_h - dst_y)
            cw = min(rw - src_x, self.canvas_w - dst_x)

            if ch > 0 and cw > 0:
                canvas[dst_y:dst_y+ch, dst_x:dst_x+cw] = \
                    result[src_y:src_y+ch, src_x:src_x+cw]

            return canvas

        return _rgba_clip_from_frame_fn(make_rgba_frame, duration)

    def create_notes_particles(self, duration: float = 30, count: int = 6):
        """
        飘动音符粒子：金色♪从底部向上飘出
        每个音符持续4秒，不同速度，透明度0.6，循环出现
        """
        # 预加载字体
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", 50)
        except OSError:
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 50)
            except OSError:
                font = ImageFont.load_default()

        note_clips = []

        for i in range(count):
            random.seed(42 + i)
            x_pos = random.randint(100, self.canvas_w - 100)
            speed = random.uniform(400, 700)
            delay = random.uniform(0, 4.0)

            # 预渲染音符图像
            note_img = Image.new('RGBA', (80, 80), (0, 0, 0, 0))
            draw = ImageDraw.Draw(note_img)
            draw.text((0, 0), "♪", font=font, fill=(255, 215, 0, 153))  # 0.6*255≈153
            note_arr = np.array(note_img)
            nh, nw = note_arr.shape[:2]

            def make_rgba_frame(t_val, _x=x_pos, _speed=speed, _delay=delay):
                cycle_t = (t_val + _delay) % 4.0
                y = self.canvas_h - cycle_t / 4.0 * _speed

                alpha = 0.6
                if y < 200:
                    alpha = 0.6 * max(0, y / 200)

                canvas = np.zeros((self.canvas_h, self.canvas_w, 4), dtype=np.uint8)
                ny = int(y)
                nx = int(_x)

                # 简单放置（音符很小，不需要复杂 alpha 混合）
                src_y = max(0, -ny)
                src_x = max(0, -nx)
                dst_y = max(0, ny)
                dst_x = max(0, nx)
                ch = min(nh - src_y, self.canvas_h - dst_y)
                cw = min(nw - src_x, self.canvas_w - dst_x)

                if ch > 0 and cw > 0:
                    a_val = int(alpha * 255)
                    note_copy = note_arr.copy()
                    note_copy[:, :, 3] = (note_copy[:, :, 3].astype(float) * alpha).astype(np.uint8)
                    canvas[dst_y:dst_y+ch, dst_x:dst_x+cw] = \
                        note_copy[src_y:src_y+ch, src_x:src_x+cw]

                return canvas

            note_clips.append(
                _rgba_clip_from_frame_fn(make_rgba_frame, duration)
            )

        return note_clips

    def create_ken_burns(self, bg_path: str, duration: float = 30):
        """
        Ken Burns背景效果：30秒内从 scale 1.0 放大到 1.06
        同时向左平移20px、向上平移30px
        """
        bg_path = Path(bg_path)
        if not bg_path.exists():
            raise FileNotFoundError(f"背景图片不存在: {bg_path}")

        # 缓存原始背景图
        raw = ImageClip(str(bg_path), duration=duration).get_frame(0)
        orig_img = Image.fromarray(raw)

        def make_frame(t):
            progress = t / duration
            scale = 1.0 + 0.06 * progress
            shift_x = -20 * progress
            shift_y = -30 * progress

            img = orig_img.copy()
            cover_scale = max(self.canvas_w / img.width,
                              self.canvas_h / img.height)
            cover_w = int(img.width * cover_scale * scale)
            cover_h = int(img.height * cover_scale * scale)
            img = img.resize((cover_w, cover_h), Image.LANCZOS)

            crop_x = int((cover_w - self.canvas_w) / 2 + shift_x)
            crop_y = int((cover_h - self.canvas_h) / 2 + shift_y)
            crop_x = max(0, min(crop_x, cover_w - self.canvas_w))
            crop_y = max(0, min(crop_y, cover_h - self.canvas_h))

            cropped = img.crop((crop_x, crop_y,
                                crop_x + self.canvas_w,
                                crop_y + self.canvas_h))
            return np.array(cropped)

        kb_clip = VideoClip(make_frame, duration=duration).with_fps(FPS)
        return kb_clip
