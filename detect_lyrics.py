"""
歌词检测工具
输入 WAV 文件路径 + 起始时间，输出每句歌词及对应时间戳
时间以起始时间为 0 秒开始计算，可直接复制到配置文件使用

用法：
  python detect_lyrics.py ./input/song.wav --start "1:04" --duration 21
  python detect_lyrics.py ./input/song.wav --start 64 --duration 21 -o lyrics.json
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_time(time_str: str) -> float:
    """将 '1:04' 或 '64' 转为秒数"""
    if ":" in time_str:
        parts = time_str.split(":")
        return int(parts[0]) * 60 + float(parts[1])
    return float(time_str)


def extract_segment(audio_path: str, start: float, duration: float | None,
                    output_path: str) -> str:
    """用 ffmpeg 裁剪音频片段"""
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
    ]
    if duration:
        cmd.extend(["-t", str(duration)])
    cmd.extend([
        "-i", audio_path,
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        output_path,
    ])
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg 裁剪失败: {result.stderr}")
        sys.exit(1)
    return output_path


def detect_lyrics(audio_path: str, language: str = "zh", model_size: str = "large-v3") -> list[dict]:
    """使用 Whisper 检测歌词及时间戳"""
    audio_path = Path(audio_path)
    if not audio_path.exists():
        print(f"错误: 文件不存在 {audio_path}")
        sys.exit(1)

    try:
        return _faster_whisper(str(audio_path), language, model_size)
    except ImportError:
        pass

    try:
        return _openai_whisper(str(audio_path), language, model_size)
    except ImportError:
        pass

    print("错误: 需要安装 Whisper：")
    print("  pip install faster-whisper")
    sys.exit(1)


def _faster_whisper(audio_path: str, language: str, model_size: str = "large-v3") -> list[dict]:
    import torch
    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute = "float16" if torch.cuda.is_available() else "int8"

    print(f"加载 faster-whisper {model_size} 模型 (device={device})...")
    model = WhisperModel(model_size, device=device, compute_type=compute)

    print("识别中，请稍候...")
    segments, info = model.transcribe(
        audio_path, language=language,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    lyrics = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            lyrics.append({
                "text": text,
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
            })
    return lyrics


def _openai_whisper(audio_path: str, language: str, model_size: str = "large-v3") -> list[dict]:
    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"加载 openai-whisper {model_size} 模型 (device={device})...")
    model = whisper.load_model(model_size, device=device)

    print("识别中，请稍候...")
    result = model.transcribe(audio_path, language=language)

    lyrics = []
    for seg in result["segments"]:
        text = seg["text"].strip()
        if text:
            lyrics.append({
                "text": text,
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
            })
    return lyrics


def main():
    parser = argparse.ArgumentParser(description="歌词检测工具")
    parser.add_argument("audio", type=str, help="音频文件路径（WAV/MP3）")
    parser.add_argument("--start", type=str, default=None,
                        help="起始时间，如 '1:04' 或 64（秒），默认从头开始")
    parser.add_argument("--duration", type=float, default=None,
                        help="检测时长（秒），默认到文件结束")
    parser.add_argument("--lang", type=str, default="zh", help="语言（默认 zh 中文）")
    parser.add_argument("--model", type=str, default="large-v3",
                        choices=["tiny", "base", "small", "medium", "large-v3"],
                        help="模型大小（默认 large-v3，最准）")
    parser.add_argument("-o", "--output", type=str, help="输出 JSON 文件路径")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"错误: 文件不存在 {audio_path}")
        sys.exit(1)

    # 如果指定了起始时间，先裁剪出片段再识别
    if args.start:
        start_sec = parse_time(args.start)
        print(f"从 {start_sec:.1f}s 开始" +
              (f"，检测 {args.duration:.1f}s" if args.duration else "，到文件结束"))

        # 裁剪到临时文件
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        extract_segment(str(audio_path), start_sec, args.duration, tmp.name)
        print(f"已裁剪片段: {tmp.name}")
        detect_path = tmp.name
    else:
        start_sec = 0
        detect_path = str(audio_path)

    lyrics = detect_lyrics(detect_path, args.lang, args.model)

    # 清理临时文件
    if args.start:
        Path(tmp.name).unlink(missing_ok=True)

    if not lyrics:
        print("未检测到歌词")
        sys.exit(0)

    print(f"\n检测到 {len(lyrics)} 句歌词：\n")
    print("-" * 60)
    for line in lyrics:
        print(f"  [{line['start']:6.2f}s - {line['end']:6.2f}s] {line['text']}")
    print("-" * 60)

    json_str = json.dumps(lyrics, ensure_ascii=False, indent=2)
    print(f"\nJSON 格式（复制到配置文件 lyrics 字段）：\n")
    print(json_str)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json_str)
        print(f"\n已保存到: {output_path}")


if __name__ == "__main__":
    main()
