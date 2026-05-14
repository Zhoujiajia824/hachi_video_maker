import subprocess
from pathlib import Path

# ========== 你每次只需要改这 3 行 ==========
input_file = r"D:\视频创作\hachi_video_maker\input\qilixiang.wav"      # 原文件路径
start_time = "00:01:20"                    # 从哪开始（时:分:秒）
duration = 5                              # 截多少秒
# ==========================================

output_file = "./input/test_audio.wav"

cmd = [
    "ffmpeg",
    "-ss", start_time,
    "-t", str(duration),
    "-i", input_file,
    "-acodec", "pcm_s16le",
    "-ar", "44100",
    "-y",  # 覆盖已存在的文件
    output_file
]

print(f"正在截取：{start_time} 开始，持续 {duration} 秒...")
subprocess.run(cmd, check=True)
print(f"✅ 已保存到：{output_file}")