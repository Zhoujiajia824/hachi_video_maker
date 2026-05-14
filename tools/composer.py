"""
视频合成 - Phase 4
按图层顺序合成最终视频：背景 → 音符 → 小八 → 字幕 → 顶部标签
"""

from pathlib import Path

from moviepy import AudioFileClip, CompositeVideoClip, VideoFileClip

from tools.animator import HachiwareAnimator, CANVAS_W, CANVAS_H, FPS
from tools.subtitle import generate_subtitle_clips, create_top_tag


def compose_video(
    bg_path: str,
    character_path: str,
    audio_path: str,
    lyrics: list,
    output_path: str,
    mode: str = "sing",
    blink_path: str | None = None,
    tag_config: dict | None = None,
    character_frames: list[str] | None = None,
    character_config: dict | None = None,
    subtitle_config: dict | None = None,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
):
    """
    合成完整翻唱视频。

    图层顺序（底→顶）：
        1. Ken Burns 背景动画
        2. 飘动音符粒子
        3. 小八人物动画（唱歌/眨眼）
        4. 歌词字幕
        5. 顶部话题标签

    参数:
        bg_path: 背景图路径
        character_path: 小八主图 PNG
        audio_path: 音频文件路径（wav/mp3）
        lyrics: 歌词列表
        output_path: 输出 MP4 路径
        mode: "sing" 或 "play"
        blink_path: 眨眼图路径（可选）
    """
    # --- 路径校验 ---
    bg_path = Path(bg_path)
    character_path = Path(character_path)
    audio_path = Path(audio_path)
    output_path = Path(output_path)

    if not bg_path.exists():
        raise FileNotFoundError(f"背景图不存在: {bg_path}")
    if not character_path.exists():
        raise FileNotFoundError(f"角色图不存在: {character_path}")
    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # --- 获取音频时长 ---
    audio_clip = AudioFileClip(str(audio_path))
    duration = audio_clip.duration

    print(f"[Composer] 音频时长: {duration:.1f}s | 画布: {canvas_w}x{canvas_h} | FPS: {FPS}")

    # --- Layer 1: Ken Burns 背景 ---
    print("[Composer] 生成 Ken Burns 背景...")
    animator = HachiwareAnimator(canvas_w, canvas_h)
    bg_clip = animator.create_ken_burns(str(bg_path), duration)

    # --- Layer 2: 音符粒子 ---
    print("[Composer] 生成音符粒子...")
    note_clips = animator.create_notes_particles(duration, count=6)

    # --- Layer 3: 小八人物动画 ---
    print("[Composer] 生成小八动画...")
    if mode == "play" and character_frames:
        print(f"[Composer] play 模式: {len(character_frames)} 帧动画...")
        char_clip = animator.create_play_animation(
            character_frames, duration, frame_dur=0.4,
            character_config=character_config,
        )
    elif blink_path and Path(blink_path).exists():
        char_clip = animator.create_blink_overlay(
            str(character_path), str(blink_path), duration,
            character_config=character_config,
        )
    else:
        char_clip = animator.create_sing_animation(str(character_path), duration,
                                                    character_config=character_config)

    # --- Layer 4: 歌词字幕 ---
    print("[Composer] 生成歌词字幕...")
    subtitle_clips = generate_subtitle_clips(lyrics, duration, subtitle_config=subtitle_config,
                                              canvas_w=canvas_w, canvas_h=canvas_h)

    # --- Layer 5: 顶部标签 ---
    print("[Composer] 生成顶部标签...")
    top_tag = create_top_tag(duration, tag_config=tag_config)

    # --- 合成所有图层 ---
    all_clips = [bg_clip] + note_clips + [char_clip] + subtitle_clips + [top_tag]

    print(f"[Composer] 合成 {len(all_clips)} 个图层...")
    final = CompositeVideoClip(all_clips, size=(canvas_w, canvas_h))
    final = final.with_audio(audio_clip)

    # --- 输出 ---
    print(f"[Composer] 渲染输出: {output_path}")
    print(f"[Composer] 预计耗时较长，请耐心等待...")

    final.write_videofile(
        str(output_path),
        fps=FPS,
        codec="libx264",
        bitrate="8000k",
        audio_codec="aac",
        audio_bitrate="320k",
        threads=4,
        preset="medium",
    )

    print(f"[Composer] 完成! 视频已保存至: {output_path}")

    # 清理资源
    audio_clip.close()
    final.close()

    return str(output_path)
