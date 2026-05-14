"""
字幕系统 - Phase 4B
生成歌词字幕片段：当前句高亮 + 其他句灰色
切换时淡入淡出 0.2 秒
支持三种歌词格式：简单列表、LRC时间戳、精确时间戳
"""

import math
import re
from pathlib import Path

from moviepy import CompositeVideoClip, TextClip

CANVAS_W = 1080
CANVAS_H = 1920
FPS = 30


def _get_font_path() -> str:
    """字体路径：优先 simhei.ttf，回退 msyh.ttc"""
    for name in ("simhei.ttf", "msyh.ttc"):
        p = Path(f"C:/Windows/Fonts/{name}")
        if p.exists():
            return str(p)
    return "simhei"


def _normalize_lyrics(lyrics: list, duration: float) -> list[tuple[str, float, float]]:
    """
    将三种歌词格式统一为 [(text, start, end), ...] 列表。
    支持格式：
      1. 精确时间戳: [{"text": "歌词", "start": 0.0, "end": 7.5}, ...]
      2. LRC 格式: ["[00:00.00]第一句", "[00:07.50]第二句", ...]
      3. 简单列表: ["第一句", "第二句", ...] → 均匀分配
    """
    if not lyrics:
        return []

    first = lyrics[0]

    # 格式1: 精确时间戳 dict
    if isinstance(first, dict):
        result = []
        for item in lyrics:
            text = item.get("text", "")
            start = float(item.get("start", 0))
            end = float(item.get("end", duration))
            result.append((text, start, min(end, duration)))
        return result

    # 格式2: LRC 时间戳
    lrc_pattern = re.compile(r"\[(\d{1,2}):(\d{2})([.:]\d{1,3})?\](.*)")
    lrc_match = lrc_pattern.match(str(first)) if isinstance(first, str) else None

    if lrc_match:
        parsed = []
        for line in lyrics:
            m = lrc_pattern.match(str(line))
            if m:
                minutes = int(m.group(1))
                seconds = int(m.group(2))
                frac = m.group(3)
                ms = float(frac[1:]) / (10 ** len(frac[1:])) if frac else 0.0
                time_sec = minutes * 60 + seconds + ms
                text = m.group(4).strip()
                parsed.append((text, time_sec))
            else:
                parsed.append((str(line), 0.0))

        result = []
        for i, (text, start) in enumerate(parsed):
            end = parsed[i + 1][1] if i + 1 < len(parsed) else duration
            result.append((text, start, min(end, duration)))
        return result

    # 格式3: 简单列表 → 均匀分配
    n = len(lyrics)
    seg_dur = duration / n
    return [(str(line), i * seg_dur, (i + 1) * seg_dur) for i, line in enumerate(lyrics)]


def generate_subtitle_clips(lyrics_list: list, duration: float = 30,
                           subtitle_config: dict | None = None,
                           canvas_w: int = CANVAS_W, canvas_h: int = CANVAS_H):
    """
    生成歌词字幕片段列表。
    支持三种歌词格式（自动检测）：简单列表、LRC时间戳、精确时间戳dict。

    每个时间段内显示全部歌词，当前句高亮白色大字，其余灰色半透明小字。
    切换时淡入淡出 0.2 秒。
    """
    if not lyrics_list:
        return []

    # 统一转换为 [(text, start, end), ...]
    timed_lyrics = _normalize_lyrics(lyrics_list, duration)
    if not timed_lyrics:
        return []

    font = _get_font_path()
    sub_cfg = subtitle_config or {}
    fade = 0.2
    line_gap = sub_cfg.get("line_gap", 75)
    base_y = sub_cfg.get("base_y", canvas_h - 180)
    highlight_size = sub_cfg.get("font_size", 68)
    show_preview = sub_cfg.get("show_preview", False)

    clips = []

    for i, (current_text, seg_start, seg_end) in enumerate(timed_lyrics):
        seg_dur = seg_end - seg_start
        if seg_dur <= 0:
            continue

        for j, (line_text, _, _) in enumerate(timed_lyrics):
            is_current = (i == j)
            # 只显示当前句（隐藏已播放和未播放的歌词）
            if not is_current:
                continue

            # y 坐标：当前句固定在 base_y，其他句按相对位置排列
            y = base_y + (j - i) * line_gap

            # 跳过超出画布的灰色句（避免 mask 合成崩溃）
            if not is_current and (y > canvas_h or y < -100):
                continue

            if is_current:
                clip = _make_highlight_clip(line_text, font, seg_dur, y, canvas_w, highlight_size)
            else:
                clip = _make_gray_clip(line_text, font, seg_dur, y, canvas_w)

            clip = clip.with_start(seg_start)

            # 淡入淡出
            if seg_dur > fade * 2:
                try:
                    from moviepy.video.fx import CrossFadeIn, CrossFadeOut
                    clip = clip.with_effects([CrossFadeIn(fade), CrossFadeOut(fade)])
                except (ImportError, Exception):
                    try:
                        from moviepy.video.fx.FadeIn import FadeIn
                        from moviepy.video.fx.FadeOut import FadeOut
                        clip = clip.with_effects([FadeIn(fade), FadeOut(fade)])
                    except (ImportError, Exception):
                        pass

            clips.append(clip)

    return clips


def _make_highlight_clip(text: str, font: str, dur: float, y: int,
                         canvas_w: int = CANVAS_W, font_size: int = 68):
    """当前高亮句：白色 + 黑色描边2px + 放大1.04"""
    try:
        clip = TextClip(
            text=text, font=font, font_size=font_size,
            color="#FFFFFF", stroke_color="black", stroke_width=2,
            size=(canvas_w - 100, None), method="caption",
            text_align="center"
        )
    except Exception:
        clip = TextClip(
            text=text, font=font, font_size=font_size,
            color="#FFFFFF",
            size=(canvas_w - 100, None), method="caption",
            text_align="center"
        )

    clip = clip.with_duration(dur).with_position(("center", y))
    clip = clip.resized(1.04)
    return clip


def _make_gray_clip(text: str, font: str, dur: float, y: int,
                    canvas_w: int = CANVAS_W):
    """灰色非当前句：#AAAAAA，60号字，透明度0.5"""
    try:
        clip = TextClip(
            text=text, font=font, font_size=60,
            color="#AAAAAA",
            size=(canvas_w - 100, None), method="caption",
            text_align="center"
        )
    except Exception:
        clip = TextClip(
            text=text, font=font, font_size=60,
            color="#AAAAAA",
            size=(canvas_w - 100, None), method="caption",
            text_align="center"
        )

    clip = clip.with_duration(dur).with_position(("center", y))
    clip = clip.with_opacity(0.5)
    return clip


def create_top_tag(duration: float = 30, tag_config: dict | None = None):
    """
    顶部话题标签，支持每行独立字号和投影效果。

    格式1 - 统一字号（向后兼容）:
        {"text": "#小八翻唱", "font_size": 36, "color": "#FFD700", "position": ["center", 120]}

    格式2 - 每行独立字号:
        {
            "lines": [
                {"text": "《疑心病》", "font_size": 50},
                {"text": "演唱：小八", "font_size": 36}
            ],
            "color": "#FFFFFF",
            "position": ["center", 120],
            "line_gap": 15
        }
    """
    defaults = {
        "text": "#小八翻唱 #chiikawa #AI翻唱",
        "font_size": 36,
        "color": "#FFD700",
        "position": ("center", 120),
        "line_gap": 10,
    }
    cfg = {**defaults, **(tag_config or {})}
    font = _get_font_path()

    # 确定每行文字及其字号
    lines_cfg = cfg.get("lines")
    if lines_cfg:
        lines = [(item.get("text", ""), item.get("font_size", cfg["font_size"]))
                 for item in lines_cfg]
    else:
        text_lines = cfg["text"].split("\n")
        lines = [(line, cfg["font_size"]) for line in text_lines]

    line_gap = cfg.get("line_gap", 10)

    # 为每行创建阴影 + 文字 clip
    clips_info = []
    current_y = 0
    max_w = 0

    for text, fs in lines:
        # 阴影层（黑色，偏移 2px）
        shadow = TextClip(text=text, font=font, font_size=fs, color="black")

        # 文字层
        try:
            main = TextClip(
                text=text, font=font, font_size=fs,
                color=cfg["color"], stroke_color="black", stroke_width=1,
            )
        except Exception:
            main = TextClip(text=text, font=font, font_size=fs, color=cfg["color"])

        sw, sh = shadow.size
        mw, mh = main.size
        line_h = max(sh, mh)
        line_w = max(sw, mw)
        max_w = max(max_w, line_w)

        clips_info.append((shadow, main, current_y, line_h))
        current_y += line_h + line_gap

    total_h = max(1, current_y - line_gap)
    max_w = max(max_w, 1)

    # 组合所有行为一个 CompositeVideoClip
    composite_clips = []
    for shadow, main, y, _ in clips_info:
        sw, _ = shadow.size
        mw, _ = main.size

        # 每行水平居中，阴影偏移 2px
        sx = (max_w - sw) // 2 + 2
        mx = (max_w - mw) // 2

        composite_clips.append(shadow.with_duration(duration).with_position((sx, y + 2)))
        composite_clips.append(main.with_duration(duration).with_position((mx, y)))

    tag = CompositeVideoClip(composite_clips, size=(max_w + 4, total_h + 4))
    tag = tag.with_duration(duration).with_position(cfg["position"])
    return tag
