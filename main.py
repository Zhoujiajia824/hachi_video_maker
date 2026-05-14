"""
小八翻唱视频生成器 - 完整版
Phase 1: 素材校验 → Phase 2: 音频处理 → Phase 3-4: 动画+合成
"""

import argparse
import json
import sys
from pathlib import Path

from tools.audio_processor import process_audio
from tools.composer import compose_video

CANVAS_PRESETS = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "3:4": (1080, 1440),
}


def resolve_canvas(config: dict) -> tuple[int, int]:
    """从配置解析画布尺寸，支持预设名和自定义尺寸"""
    canvas = config.get("canvas", "9:16")
    if isinstance(canvas, str):
        if canvas in CANVAS_PRESETS:
            return CANVAS_PRESETS[canvas]
        raise ValueError(f"未知画布预设: {canvas}，可选: {', '.join(CANVAS_PRESETS)}")
    if isinstance(canvas, dict):
        w = canvas.get("width", 1080)
        h = canvas.get("height", 1920)
        return (int(w), int(h))
    return (1080, 1920)


def validate_inputs(config: dict, skip_audio: bool = False) -> list[str]:
    """Phase 1: 素材校验，返回错误列表（空列表=全部通过）"""
    errors = []

    # 必须存在的文件（song 在 skip_audio 模式下不需要）
    required = {
        "bg": "背景图",
        "character": "小八角色图",
    }
    if not skip_audio:
        required["song"] = "原唱歌曲"
    for key, label in required.items():
        path = config.get(key)
        if not path:
            errors.append(f"缺少参数: {key}（{label}）")
        elif not Path(path).exists():
            errors.append(f"{label}不存在: {path}")

    # 可选文件
    if config.get("blink") and not Path(config["blink"]).exists():
        errors.append(f"眨眼图不存在: {config['blink']}")

    # 歌词
    lyrics = config.get("lyrics")
    if not lyrics or len(lyrics) == 0:
        errors.append("歌词列表不能为空")
    elif isinstance(lyrics, list):
        # 校验精确时间戳格式
        if isinstance(lyrics[0], dict):
            for i, item in enumerate(lyrics):
                if "text" not in item:
                    errors.append(f"歌词第{i+1}项缺少 text 字段")
                if "start" not in item or "end" not in item:
                    errors.append(f"歌词第{i+1}项缺少 start/end 字段")
                elif item["start"] >= item["end"]:
                    errors.append(f"歌词第{i+1}项 start >= end")

    # mode 校验
    mode = config.get("mode", "sing")
    if mode == "play" and not config.get("character_frames"):
        print("[校验] play 模式需要多帧素材，自动降级为 sing 模式")
        config["mode"] = "sing"
    elif mode == "play" and config.get("character_frames"):
        missing = [p for p in config["character_frames"] if not Path(p).exists()]
        if missing:
            errors.append(f"play 模式帧图片不存在: {', '.join(missing)}")

    # highlight 格式校验
    highlight = config.get("highlight", "auto")
    if highlight.lower() != "auto" and "-" not in highlight:
        errors.append(f"highlight 格式错误: {highlight}，应为 '2:15-2:45' 或 'auto'")

    return errors


def print_checklist():
    """首次运行检查清单"""
    print("=" * 50)
    print("小八翻唱视频生成器")
    print("=" * 50)
    print()
    print("环境检查:")

    checks = []

    # FFmpeg
    import shutil
    if shutil.which("ffmpeg"):
        checks.append(("FFmpeg", True))
    else:
        checks.append(("FFmpeg", False))

    # RVC 模型
    model_dir = Path("./models/hachiware")
    has_pth = list(model_dir.glob("*.pth")) if model_dir.exists() else []
    has_index = list(model_dir.glob("*.index")) if model_dir.exists() else []
    if has_pth:
        checks.append((f"RVC 模型 ({has_pth[0].name})", True))
    else:
        checks.append(("RVC 模型", False))

    if has_index:
        checks.append((f"索引文件 ({has_index[0].name})", True))

    # Python 包
    for pkg in ["torch", "demucs", "moviepy", "soundfile"]:
        try:
            __import__(pkg)
            checks.append((pkg, True))
        except ImportError:
            checks.append((pkg, False))

    for name, ok in checks:
        status = "OK" if ok else "MISSING"
        print(f"  [{'OK' if ok else '!!':>2}] {name}")

    missing = [n for n, ok in checks if not ok]
    if missing:
        print(f"\n缺少: {', '.join(missing)}")
        print("请先安装缺失的依赖")

    print()
    return len(missing) == 0


def run_pipeline(config: dict, skip_audio: bool = False):
    """
    执行完整流水线。

    参数:
        config: 配置字典，包含所有输入参数
        skip_audio: 为 True 时跳过 Phase 2（直接使用 audio_path）
    """
    # ─── Phase 1: 素材校验 ───
    print("\n[Phase 1] 素材校验...")
    errors = validate_inputs(config, skip_audio=skip_audio)
    if skip_audio:
        audio_path = config.get("audio_path", "./input/test_audio.wav")
        if not Path(audio_path).exists():
            errors.append(f"音频文件不存在: {audio_path}")
    if errors:
        for e in errors:
            print(f"  ERROR: {e}")
        raise ValueError("素材校验失败，请检查以上错误")

    print("[Phase 1] 校验通过!")

    # ─── Phase 2: 音频处理 ───
    if skip_audio:
        audio_path = config.get("audio_path", "./input/test_audio.wav")
        print(f"\n[Phase 2] 跳过，使用现有音频: {audio_path}")
    else:
        print("\n[Phase 2] 音频处理...")
        audio_path = str(process_audio(
            song_path=config["song"],
            highlight=config.get("highlight", "auto"),
            model_dir=config.get("model_dir", "./models/hachiware/"),
            pitch_change=config.get("pitch_change", 0),
            temp_dir="./temp",
            output_audio="./temp/final_audio.wav",
            index_rate=config.get("index_rate", 0.75),
            start_time=config.get("start_time"),
            duration=config.get("duration"),
            protect=config.get("protect", 0.33),
            filter_radius=config.get("filter_radius", 3),
            acappella=config.get("acappella", False),
        ))

    # ─── Phase 3 + 4: 动画 + 视频合成 ───
    canvas_w, canvas_h = resolve_canvas(config)
    print(f"\n[Phase 3-4] 动画生成 + 视频合成 (画布: {canvas_w}x{canvas_h})...")
    output = compose_video(
        bg_path=config["bg"],
        character_path=config["character"],
        audio_path=audio_path,
        lyrics=config["lyrics"],
        output_path=config.get("output", "./output/output.mp4"),
        mode=config.get("mode", "sing"),
        blink_path=config.get("blink"),
        tag_config=config.get("tag_config"),
        character_frames=config.get("character_frames"),
        character_config=config.get("character_config"),
        subtitle_config=config.get("subtitle_config"),
        canvas_w=canvas_w,
        canvas_h=canvas_h,
    )

    print("\n" + "=" * 50)
    print(f"视频生成成功: {output}")
    print("=" * 50)
    return output


def parse_args():
    parser = argparse.ArgumentParser(description="小八翻唱视频生成器")
    parser.add_argument("--config", type=str, help="JSON 配置文件路径")
    parser.add_argument("--skip-audio", action="store_true",
                        help="跳过音频处理，直接使用现有音频")
    return parser.parse_args()


def main():
    args = parse_args()

    # 打印检查清单
    print_checklist()

    if args.config:
        # 从 JSON 文件加载配置
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
    else:
        # 默认测试配置
        config = {
            "song": "./input/song.mp3",
            "highlight": "auto",
            "bg": "./input/bg.jpg",
            "character": "./input/hachi.png",
            "blink": None,
            "lyrics": [
                "当离别开出花",
                "伸出新长的枝桠",
                "像冬去春来",
                "等待新芽落下",
            ],
            "mode": "sing",
            "output": "./output/test.mp4",
            "model_dir": "./models/hachiware/",
            "pitch_change": 0,
        }

    try:
        run_pipeline(config, skip_audio=args.skip_audio)
    except (FileNotFoundError, ValueError) as e:
        print(f"\n错误: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n用户中断")
        sys.exit(130)
    except Exception as e:
        print(f"\n生成失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
