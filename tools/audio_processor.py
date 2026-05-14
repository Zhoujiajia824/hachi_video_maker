"""
音频处理 - Phase 2
demucs 人声分离 → RVC 音色转换 → 混合伴奏 → 裁剪 → 导出
支持自定义起始时间/持续时间、Whisper 自动歌词识别
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

# 默认路径
TEMP_DIR = Path("./temp")
MODEL_DIR = Path("./models/hachiware")


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def parse_time(time_str: str) -> float:
    """将 '2:15' 或 '135' 转为秒数"""
    if ":" in time_str:
        parts = time_str.split(":")
        return int(parts[0]) * 60 + float(parts[1])
    return float(time_str)


def parse_highlight(highlight: str, total_duration: float) -> tuple[float, float]:
    """
    解析 highlight 参数，返回 (start, end) 秒数。
    - "2:15-2:45" → (135.0, 165.0)
    - "auto"      → 自动检测最响30秒
    """
    if highlight.strip().lower() == "auto":
        return auto_detect_highlight(total_duration)

    parts = highlight.split("-")
    if len(parts) != 2:
        raise ValueError(f"highlight 格式错误: {highlight}，应为 '2:15-2:45' 或 'auto'")

    start = parse_time(parts[0].strip())
    end = parse_time(parts[1].strip())
    return (start, end)


def auto_detect_highlight(total_duration: float, segment_len: float = 30.0) -> tuple[float, float]:
    """
    自动检测歌曲中响度最大且连续的30秒段落。
    使用 librosa 分析能量分布。
    """
    import librosa

    print("[Audio] 自动检测高潮段落...")

    # 这里需要先加载文件，在调用处会传入具体路径
    # 暂时返回中间30秒
    if total_duration <= segment_len:
        return (0.0, total_duration)

    start = max(0, total_duration / 2 - segment_len / 2)
    return (start, start + segment_len)


def auto_detect_highlight_from_file(audio_path: str, segment_len: float = 30.0) -> tuple[float, float]:
    """从音频文件自动检测高潮段落"""
    import librosa

    print("[Audio] 加载音频分析响度...")
    y, sr = librosa.load(audio_path, sr=None)
    total_duration = len(y) / sr

    if total_duration <= segment_len:
        return (0.0, total_duration)

    # 按帧计算 RMS 能量
    hop_length = 512
    frame_length = 2048
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    frames_per_seg = int(segment_len * sr / hop_length)

    # 滑动窗口求每段总能量
    best_start_frame = 0
    best_energy = 0
    for i in range(len(rms) - frames_per_seg):
        energy = np.sum(rms[i:i + frames_per_seg])
        if energy > best_energy:
            best_energy = energy
            best_start_frame = i

    start_time = best_start_frame * hop_length / sr
    end_time = start_time + segment_len

    # 不超出歌曲长度
    if end_time > total_duration:
        end_time = total_duration
        start_time = max(0, end_time - segment_len)

    print(f"[Audio] 检测到高潮段落: {start_time:.1f}s - {end_time:.1f}s")
    return (start_time, end_time)


# ──────────────────────────────────────────────
# Step 2a: demucs 人声分离
# ──────────────────────────────────────────────

def separate_vocals(song_path: str, temp_dir: Path = TEMP_DIR) -> tuple[Path, Path]:
    """
    使用 demucs 分离人声和伴奏。
    返回 (vocals_path, no_vocals_path)
    """
    song_path = Path(song_path)
    if not song_path.exists():
        raise FileNotFoundError(f"歌曲文件不存在: {song_path}")

    print(f"[Audio] demucs 分离人声: {song_path.name}")

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "--out", str(temp_dir),
        str(song_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

    if result.returncode != 0:
        raise RuntimeError(f"demucs 失败:\n{result.stderr}")

    # demucs 输出路径: temp/htdemucs/{song_name}/vocals.wav
    song_stem = song_path.stem
    demucs_out = temp_dir / "htdemucs" / song_stem

    vocals_path = demucs_out / "no_vocals.wav"  # 伴奏（无人生）
    no_vocals_path = demucs_out / "vocals.wav"   # 人声
    # 注意：demucs --two-stems=vocals 输出 vocals.wav 和 no_vocals.wav
    # vocals.wav = 人声, no_vocals.wav = 伴奏
    vocals_path = demucs_out / "vocals.wav"
    accompaniment_path = demucs_out / "no_vocals.wav"

    if not vocals_path.exists():
        raise FileNotFoundError(f"demucs 输出未找到: {vocals_path}")

    print(f"[Audio] 人声: {vocals_path}")
    print(f"[Audio] 伴奏: {accompaniment_path}")
    return vocals_path, accompaniment_path


# ──────────────────────────────────────────────
# Step 2b: RVC 音色转换
# ──────────────────────────────────────────────

def convert_voice_rvc(
    vocals_path: str,
    model_dir: str = "./models/hachiware/",
    pitch_change: int = 0,
    output_path: str = "./temp/hachi_vocals.wav",
    index_rate: float = 0.75,
    protect: float = 0.33,
    filter_radius: int = 3,
) -> Path:
    """
    使用 RVC 模型将人声转换为小八音色。

    需要 RVC 推理环境。支持的调用方式（按优先级）：
      1. rvc_python 包（pip install rvc-python）
      2. 本地 RVC-WebUI 的 infer_cli.py
      3. 如果都不可用，返回原始人声并提示用户
    """
    model_dir = Path(model_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 查找 .pth 模型文件
    pth_files = list(model_dir.glob("*.pth"))
    if not pth_files:
        raise FileNotFoundError(
            f"RVC 模型未找到: {model_dir}/*.pth\n"
            "请先将小八 RVC 模型放入 ./models/hachiware/"
        )
    model_path = pth_files[0]

    # 查找 .index 文件（可选）
    index_files = list(model_dir.glob("*.index"))
    index_path = index_files[0] if index_files else None

    print(f"[Audio] RVC 转换: {model_path.name}")
    if index_path:
        print(f"[Audio] 使用索引: {index_path.name}")

    # 尝试方式1: rvc_python 包
    try:
        return _rvc_via_python(str(vocals_path), str(model_path),
                               str(index_path) if index_path else None,
                               pitch_change, str(output_path), index_rate)
    except ImportError:
        pass

    # 尝试方式2: 本地 infer_cli.py
    try:
        return _rvc_via_cli(str(vocals_path), str(model_path),
                            str(index_path) if index_path else None,
                            pitch_change, str(output_path), index_rate,
                            protect=protect, filter_radius=filter_radius)
    except FileNotFoundError:
        pass

    # 所有方式都失败，提示用户
    print("=" * 60)
    print("[Audio] RVC 推理环境未就绪！")
    print("请选择以下方式之一安装 RVC：")
    print()
    print("方式1: pip install rvc-python")
    print("方式2: 下载 RVC-WebUI 并将 infer_cli.py 放入项目目录")
    print("       https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI")
    print()
    print("当前将使用原始人声（未经小八音色转换）")
    print("=" * 60)

    # 回退：直接复制原始人声
    shutil.copy2(str(vocals_path), str(output_path))
    return output_path


def _rvc_via_python(vocals_path, model_path, index_path, pitch_change, output_path, index_rate=0.75):
    """通过 rvc_python 包调用 RVC"""
    from rvc_python.infer import infer_audio

    print("[Audio] 使用 rvc_python 包进行推理...")
    infer_audio(
        input_path=vocals_path,
        output_path=output_path,
        model_path=model_path,
        index_path=index_path,
        pitch_change=pitch_change,
        f0_method="rmvpe",
        index_rate=index_rate,
    )
    return Path(output_path)


def _rvc_via_cli(vocals_path, model_path, index_path, pitch_change, output_path, index_rate=0.75, **kwargs):
    """通过本地 RVC-WebUI 的 infer_cli.py 脚本调用 RVC"""
    # 搜索 RVC-WebUI 目录（infer_cli.py 在 tools/ 子目录下）
    candidates = [
        Path("../RVC-WebUI/tools/infer_cli.py"),
        Path("../../RVC-WebUI/tools/infer_cli.py"),
    ]
    for parent in Path(".").resolve().parents[:4]:
        for match in parent.glob("RVC-WebUI/tools/infer_cli.py"):
            candidates.append(match)
        for match in parent.glob("RVC*/tools/infer_cli.py"):
            candidates.append(match)

    infer_cli = None
    for c in candidates:
        if c.exists():
            infer_cli = c
            break

    if infer_cli is None:
        raise FileNotFoundError("infer_cli.py not found")

    rvc_dir = infer_cli.parent.parent.resolve()  # tools/ 的上级 = RVC-WebUI 根目录
    model_pth = Path(model_path).resolve()
    model_name = model_pth.name

    # RVC 要求模型在 assets/weights/ 目录下
    weights_dir = rvc_dir / "assets" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    target_model = weights_dir / model_name
    if not target_model.exists():
        shutil.copy2(str(model_pth), str(target_model))
        print(f"[Audio] 复制模型到: {target_model}")

    # 复制 index 到 RVC 目录（避免中文路径导致 faiss 读取失败）
    local_index = None
    if index_path:
        src_index = Path(index_path).resolve()
        local_index = weights_dir / (model_pth.stem + ".index")
        if not local_index.exists():
            shutil.copy2(str(src_index), str(local_index))
            print(f"[Audio] 复制索引到: {local_index}")

    print(f"[Audio] 使用 infer_cli.py: {infer_cli}")

    protect = kwargs.get("protect", 0.33)
    filter_radius = kwargs.get("filter_radius", 3)

    cmd = [
        sys.executable, str(infer_cli),
        "--input_path", str(Path(vocals_path).resolve()),
        "--opt_path", str(Path(output_path).resolve()),
        "--model_name", model_name,
        "--f0up_key", str(pitch_change),
        "--f0method", "rmvpe",
        "--index_rate", str(index_rate),
        "--protect", str(protect),
        "--filter_radius", str(filter_radius),
    ]
    if local_index and local_index.exists():
        cmd.extend(["--index_path", str(local_index)])

    print(f"[Audio] RVC 命令: {' '.join(cmd)}")

    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(rvc_dir),
    )
    if result.returncode != 0:
        raise RuntimeError(f"RVC 推理失败:\n{result.stderr}\n{result.stdout}")

    return Path(output_path)


# ──────────────────────────────────────────────
# Step 2c: 混合人声 + 伴奏
# ──────────────────────────────────────────────

def mix_audio(
    vocals_path: str,
    accompaniment_path: str,
    output_path: str = "./temp/mixed_audio.wav",
    vocals_vol: float = 1.0,
    accompaniment_vol: float = 0.85,
) -> Path:
    """
    混合转换后的人声和原始伴奏。
    """
    print("[Audio] 混合人声 + 伴奏...")

    # 读取两个音频
    vocal_data, vocal_sr = sf.read(vocals_path)
    acc_data, acc_sr = sf.read(accompaniment_path)

    # 统一采样率
    if vocal_sr != acc_sr:
        import librosa
        vocal_data = librosa.resample(vocal_data, orig_sr=vocal_sr, target_sr=acc_sr)
        vocal_sr = acc_sr

    # 统一声道数（转立体声）
    if vocal_data.ndim == 1:
        vocal_data = np.column_stack([vocal_data, vocal_data])
    if acc_data.ndim == 1:
        acc_data = np.column_stack([acc_data, acc_data])

    # 对齐长度（取较短的）
    min_len = min(len(vocal_data), len(acc_data))
    vocal_data = vocal_data[:min_len]
    acc_data = acc_data[:min_len]

    # 混合
    mixed = vocal_data * vocals_vol + acc_data * accompaniment_vol

    # 防止削波
    max_val = np.max(np.abs(mixed))
    if max_val > 1.0:
        mixed = mixed / max_val * 0.95

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), mixed, vocal_sr)

    print(f"[Audio] 混合输出: {output_path}")
    return output_path


# ──────────────────────────────────────────────
# Step 2d: 裁剪
# ──────────────────────────────────────────────

def trim_audio(
    audio_path: str,
    start: float,
    end: float,
    output_path: str = "./temp/final_audio.wav",
) -> Path:
    """裁剪音频到指定时间段"""
    print(f"[Audio] 裁剪: {start:.1f}s - {end:.1f}s")

    data, sr = sf.read(audio_path)

    start_sample = int(start * sr)
    end_sample = int(end * sr)

    # 边界检查
    start_sample = max(0, start_sample)
    end_sample = min(len(data), end_sample)

    trimmed = data[start_sample:end_sample]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), trimmed, sr)

    duration = len(trimmed) / sr
    print(f"[Audio] 最终音频: {duration:.1f}s, {sr}Hz")
    return output_path


# ──────────────────────────────────────────────
# 主函数：完整音频处理流水线
# ──────────────────────────────────────────────

def process_audio(
    song_path: str,
    highlight: str = "auto",
    model_dir: str = "./models/hachiware/",
    pitch_change: int = 0,
    temp_dir: str = "./temp",
    output_audio: str = "./temp/final_audio.wav",
    index_rate: float = 0.75,
    start_time: float | str | None = None,
    duration: float | None = None,
    protect: float = 0.33,
    filter_radius: int = 3,
    acappella: bool = False,
) -> Path:
    """
    完整音频处理流水线。

    裁剪时段由以下方式决定（优先级从高到低）：
      1. start_time + duration 参数
      2. highlight 参数，如 "2:15-2:45" 或 "auto"
    """
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("[Audio] Phase 2: 音频处理开始")
    print("=" * 50)

    # Step 1: 确定裁剪时段
    if start_time is not None:
        start = parse_time(str(start_time)) if isinstance(start_time, str) else float(start_time)
        dur = duration if duration else 30.0
        end = start + dur
        print(f"[Audio] 指定段落: {start:.1f}s - {end:.1f}s ({dur:.1f}s)")
    elif highlight.strip().lower() == "auto":
        start, end = auto_detect_highlight_from_file(song_path)
        print(f"[Audio] 自动检测段落: {start:.1f}s - {end:.1f}s ({end - start:.1f}s)")
    else:
        start, end = parse_highlight(highlight, 0)
        print(f"[Audio] 目标段落: {start:.1f}s - {end:.1f}s ({end - start:.1f}s)")

    # Step 2: demucs 分离人声
    vocals_path, accompaniment_path = separate_vocals(song_path, temp_dir)

    # Step 3: RVC 转换
    hachi_vocals = convert_voice_rvc(
        str(vocals_path), model_dir, pitch_change,
        str(temp_dir / "hachi_vocals.wav"),
        index_rate=index_rate,
        protect=protect,
        filter_radius=filter_radius,
    )

    # Step 4: 混合（清唱模式跳过）
    if acappella:
        print("[Audio] 清唱模式，跳过混合伴奏")
        audio_to_trim = str(hachi_vocals)
    else:
        mixed_path = mix_audio(
            str(hachi_vocals), str(accompaniment_path),
            str(temp_dir / "mixed_audio.wav"),
        )
        audio_to_trim = str(mixed_path)

    # Step 5: 裁剪
    final_path = trim_audio(audio_to_trim, start, end, output_audio)

    print("=" * 50)
    print(f"[Audio] Phase 2 完成! 输出: {final_path}")
    print("=" * 50)

    return final_path


# ──────────────────────────────────────────────
# 自动歌词识别（Whisper）
# ──────────────────────────────────────────────

def transcribe_lyrics(audio_path: str, language: str = "zh") -> list[dict]:
    """
    使用 Whisper 自动识别音频中的歌词及时间戳。

    参数:
        audio_path: 音频文件路径
        language: 语言代码，默认 "zh"（中文）

    返回:
        [{"text": "歌词", "start": 0.0, "end": 3.5}, ...]
    """
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")

    # 尝试 faster-whisper（更快，推荐）
    try:
        return _transcribe_faster_whisper(str(audio_path), language)
    except ImportError:
        pass

    # 尝试 openai-whisper
    try:
        return _transcribe_openai_whisper(str(audio_path), language)
    except ImportError:
        pass

    raise ImportError(
        "歌词自动识别需要 Whisper，请安装以下任一：\n"
        "  pip install faster-whisper  （推荐，速度快）\n"
        "  pip install openai-whisper"
    )


def _transcribe_faster_whisper(audio_path: str, language: str) -> list[dict]:
    """使用 faster-whisper 进行歌词识别"""
    from faster_whisper import WhisperModel

    print("[Audio] 使用 faster-whisper 识别歌词...")

    model = WhisperModel("medium", device="cuda" if torch.cuda.is_available() else "cpu",
                         compute_type="float16" if torch.cuda.is_available() else "int8")

    segments, info = model.transcribe(audio_path, language=language, vad_filter=True,
                                       vad_parameters=dict(min_silence_duration_ms=500))

    lyrics = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            lyrics.append({
                "text": text,
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
            })
            print(f"  [{seg.start:.1f}s-{seg.end:.1f}s] {text}")

    print(f"[Audio] 识别到 {len(lyrics)} 句歌词")
    return lyrics


def _transcribe_openai_whisper(audio_path: str, language: str) -> list[dict]:
    """使用 openai-whisper 进行歌词识别"""
    import whisper

    print("[Audio] 使用 openai-whisper 识别歌词...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model("medium", device=device)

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
            print(f"  [{seg['start']:.1f}s-{seg['end']:.1f}s] {text}")

    print(f"[Audio] 识别到 {len(lyrics)} 句歌词")
    return lyrics
