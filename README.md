# 小八翻唱视频生成器 - 使用说明

自动生成小八（Hachiware）翻唱短视频，输出抖音 9:16 竖版 MP4。

## 目录

- [环境要求](#环境要求)
- [安装步骤](#安装步骤)
- [快速开始](#快速开始)
- [配置文件详解](#配置文件详解)
- [运行方式](#运行方式)
- [项目结构](#项目结构)
- [常见问题](#常见问题)

---

## 环境要求

| 组件 | 说明 |
|------|------|
| Python 3.10+ | 推荐 Conda 管理 |
| FFmpeg | 需加入系统 PATH |
| NVIDIA GPU | 推荐显存 6GB+（如 RTX 3060） |
| RVC 模型 | 小八音色模型（.pth + .index） |

## 安装步骤

### 1. 创建 Conda 环境

```bash
conda create -n xiaoba python=3.10
conda activate xiaoba
```

### 2. 安装 PyTorch（根据 CUDA 版本选择）

```bash
# CUDA 11.8（RTX 30 系列）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.8（RTX 40/50 系列）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 仅 CPU（无显卡）
pip install torch torchvision torchaudio
```

### 3. 安装项目依赖

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 4. 安装 RVC-WebUI（音色转换）

```bash
cd D:\
git clone --depth 1 https://ghfast.top/https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git RVC-WebUI
cd RVC-WebUI
pip install librosa soundfile scipy praat-parselmouth pyworld faiss-cpu resampy ffmpeg-python av -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install fairseq==0.12.2 --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install hydra-core omegaconf bitarray sacrebleu regex editdistance ordered-set python-dotenv fastapi uvicorn websockets tqdm tensorboardX matplotlib colorama cython -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 5. 放置模型文件

```bash
# RVC 模型放到项目目录
# ./models/hachiware/小八.pth
# ./models/hachiware/小八.index

# 复制到 RVC-WebUI
mkdir D:\RVC-WebUI\assets\weights
copy "项目路径\models\hachiware\小八.pth" "D:\RVC-WebUI\assets\weights\小八.pth"
```

### 6. 下载 HuBERT 和 RMVPE 模型

将 `hubert_base.pt` 和 `rmvpe.pt` 放入 `D:\RVC-WebUI\assets\` 对应目录：

```
D:\RVC-WebUI\assets\hubert\hubert_base.pt
D:\RVC-WebUI\assets\rmvpe\rmvpe.pt
```

---

## 快速开始

### 1. 准备素材

将素材放入 `input/` 目录：

```
input/
  song.mp3          # 原唱歌曲
  bg.jpg            # 背景图（竖版优先）
  hachi.png         # 小八角色 PNG
```

### 2. 创建配置文件 `my_config.json`

```json
{
  "song": "./input/song.mp3",
  "start_time": "1:45",
  "duration": 30,
  "bg": "./input/bg.jpg",
  "character": "./input/hachi.png",
  "lyrics": [
    {"text": "第一句歌词", "start": 0.0, "end": 3.75},
    {"text": "第二句歌词", "start": 3.75, "end": 7.5},
    {"text": "第三句歌词", "start": 7.5, "end": 11.25},
    {"text": "第四句歌词", "start": 11.25, "end": 15.0}
  ],
  "mode": "sing",
  "output": "./output/my_video.mp4"
}
```

### 3. 运行

```bash
conda activate xiaoba
python main.py --config my_config.json
```

---

## 配置文件详解

### 必填字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `bg` | string | 背景图路径（JPG/PNG） |
| `character` | string | 小八主图 PNG 路径 |
| `lyrics` | array | 歌词列表（见下方格式说明） |

### canvas - 画布尺寸（可选）

| 预设名 | 分辨率 | 说明 |
|--------|--------|------|
| `"9:16"` | 1080x1920 | 抖音竖版（默认） |
| `"16:9"` | 1920x1080 | B站/YouTube 横版 |
| `"1:1"` | 1080x1080 | Instagram 方形 |
| `"4:5"` | 1080x1350 | Instagram 竖版 |
| `"3:4"` | 1080x1440 | 常见竖版 |

使用预设：
```json
"canvas": "16:9"
```

自定义尺寸：
```json
"canvas": {"width": 1920, "height": 1080}
```

省略则默认 `"9:16"`（1080x1920）。

### 音频相关（Phase 2）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `song` | string | - | 原唱歌曲路径（MP3/WAV），`--skip-audio` 模式下不需要 |
| `start_time` | string/number | - | 裁剪起始时间，如 `"1:45"` 或 `105`。优先级高于 `highlight` |
| `duration` | number | 30 | 裁剪持续时间（秒） |
| `highlight` | string | `"auto"` | 裁剪时段，如 `"2:15-2:45"` 或 `"auto"`（自动检测高潮） |
| `model_dir` | string | `"./models/hachiware/"` | RVC 模型目录 |
| `pitch_change` | number | 0 | 变调半音数。正值升调，负值降调 |
| `index_rate` | number | 0.75 | 音色相似度。0-1，越低越清晰 |
| `protect` | number | 0.33 | 防破音保护。0-0.5，越大越保护 |
| `filter_radius` | number | 3 | 音高平滑度。0-10，越大越平滑 |
| `acappella` | boolean | false | 清唱模式。`true` = 只输出人声，不加伴奏 |

### 动画相关

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `mode` | string | `"sing"` | `"sing"` 唱歌模式 / `"play"` 弹琴模式 |
| `blink` | string | - | 眨眼图 PNG 路径（可选，仅 sing 模式） |
| `character_frames` | array | - | 弹琴模式多帧 PNG 路径列表（仅 play 模式） |

### character_config - 人物配置（可选）

控制人物的大小和位置：

```json
"character_config": {
  "height": 0.45,      // 人物高度占画面比例，0.45 = 45%
  "pos_x": 0.5,        // 水平位置，0=最左，0.5=居中，1=最右
  "pos_y": 0.55,       // 垂直位置（人物底部），0=顶部，1=底部
  "frame_dur": 0.25    // play 模式每帧显示秒数，越小切换越快
}
```

所有字段均可省略，省略则使用默认值。

**示例**：
- 人物更大：`"height": 0.6`
- 人物偏左：`"pos_x": 0.3`
- 人物偏上：`"pos_y": 0.4`

### subtitle_config - 歌词位置配置（可选）

```json
"subtitle_config": {
  "base_y": 1740,      // 当前高亮歌词的 y 坐标（画布高 1920）
  "line_gap": 75       // 歌词行间距（像素）
}
```

- `base_y` 越小 = 歌词越靠上，越大 = 越靠下
- 默认 `1740`（底部向上 180px）

### tag_config - 顶部标签配置（可选）

```json
"tag_config": {
  "text": "#小八翻唱 #chiikawa",
  "font_size": 100,
  "color": "#FFD700",
  "position": ["center", 360]
}
```

### 歌词格式

支持三种格式，自动检测：

**格式1：精确时间戳（推荐）**

每句歌词带独立的开始和结束时间，最灵活：

```json
"lyrics": [
  {"text": "窗外的麻雀", "start": 0.0, "end": 3.75},
  {"text": "在电线杆上多嘴", "start": 3.75, "end": 7.5}
]
```

**格式2：LRC 时间戳**

每句歌词从指定时间开始，结束时间为下一句开始时间：

```json
"lyrics": [
  "[00:00.00]窗外的麻雀",
  "[00:03.75]在电线杆上多嘴"
]
```

**格式3：简单列表（均匀分配）**

所有歌词平均分配时间：

```json
"lyrics": ["第一句", "第二句", "第三句", "第四句"]
```

---

## 运行方式

### 完整流水线（含音频处理）

```bash
python main.py --config my_config.json
```

流程：素材校验 → demucs 分离人声 → RVC 音色转换 → 混合伴奏 → 裁剪 → 动画合成 → 输出 MP4

### 跳过音频处理（测试用）

如果已有裁好的音频文件，可跳过 Phase 2：

```bash
python main.py --config my_config.json --skip-audio
```

此模式不需要 `song` 字段，直接使用 `./input/test_audio.wav` 或配置中的 `audio_path`。

### 手动裁剪音频

使用项目自带的 `cut_audio.py`：

```python
# 编辑 cut_audio.py 顶部 3 行
input_file = r"D:\歌曲路径\song.mp3"
start_time = "00:01:45"
duration = 30
```

```bash
python cut_audio.py
```

### 歌词检测工具（detect_lyrics.py）

使用 Whisper 自动检测音频中的歌词及时间戳，输出可直接复制到配置文件 `lyrics` 字段的 JSON 格式。

**依赖安装**（首次使用）：

```bash
pip install faster-whisper -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**基本用法**：

```bash
# 检测整首歌曲
python detect_lyrics.py ./input/song.wav

# 指定起始时间和时长（时间以起始时间为 0 秒）
python detect_lyrics.py ./input/song.wav --start "1:04" --duration 21

# 保存结果到文件
python detect_lyrics.py ./input/song.wav --start "1:04" --duration 21 -o lyrics.json
```

**提高准确率**：使用 demucs 分离出的纯人声文件检测，效果更好：

```bash
# 先运行一次 main.py 让 demucs 分离人声，然后用纯人声检测
python detect_lyrics.py ./temp/htdemucs/歌曲名/vocals.wav --start "1:04" --duration 21 --model medium
```

**参数说明**：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `audio` | 音频文件路径（必填） | - |
| `--start` | 起始时间，如 `"1:04"` 或 `64` | 从头开始 |
| `--duration` | 检测时长（秒） | 到文件结束 |
| `--lang` | 语言 | `zh`（中文） |
| `--model` | Whisper 模型大小：`tiny`/`base`/`small`/`medium`/`large-v3` | `large-v3` |
| `-o` | 输出 JSON 文件路径 | 打印到终端 |

**输出示例**：

```
检测到 5 句歌词：

------------------------------------------------------------
  [  0.00s -   3.00s] 我和你猜了又猜 想过再想
  [  3.00s -   4.08s] 决定分开
  [  4.08s -   7.35s] 为什么我们的结局 还是没有例外
------------------------------------------------------------
```

直接复制 JSON 输出到配置文件的 `"lyrics"` 字段即可。如果检测结果不够准确，建议手动微调时间戳。

---

## 项目结构

```
hachi_video_maker/
├── main.py                  # 主入口：流水线调度
├── detect_lyrics.py         # 歌词检测工具（Whisper）
├── cut_audio.py             # 手动音频裁剪工具
├── config_qilixiang.json    # 七里香配置示例
├── config_play_test.json    # 弹琴模式配置示例
├── config_test.json         # 5秒快速测试配置
├── requirements.txt         # Python 依赖清单
├── CLAUDE.md                # 项目开发规范
├── README.md                # 本文件
│
├── tools/
│   ├── __init__.py
│   ├── audio_processor.py   # Phase 2: 音频处理
│   ├── animator.py          # Phase 3: 动画系统
│   ├── subtitle.py          # Phase 4B: 字幕系统
│   └── composer.py          # Phase 4: 视频合成
│
├── input/                   # 输入素材目录
│   ├── song.mp3
│   ├── bg.jpg
│   ├── hachi.png
│   └── hachi_1~8.png        # 弹琴模式多帧
│
├── models/hachiware/        # RVC 模型目录
│   ├── 小八.pth
│   └── 小八.index
│
├── output/                  # 输出目录
│   └── *.mp4
│
└── temp/                    # 临时文件（自动生成）
    ├── htdemucs/            # demucs 分离结果
    ├── hachi_vocals.wav     # RVC 转换后的人声
    ├── mixed_audio.wav      # 混合后的音频
    └── final_audio.wav      # 最终裁剪的音频
```

### 执行流程

```
Phase 1: 素材校验
  └── 检查文件存在性、歌词格式、模式降级

Phase 2: 音频处理（audio_processor.py）
  ├── demucs 分离人声/伴奏
  ├── RVC 转换人声为小八音色
  ├── 混合人声 + 伴奏（清唱模式跳过）
  └── 裁剪到指定时间段

Phase 3: 动画生成（animator.py）
  ├── Ken Burns 背景缩放效果
  ├── 飘动音符粒子
  ├── 小八人物动画（唱歌/弹琴/眨眼）
  └── 自动抠除白底（BFS flood-fill）

Phase 4: 视频合成（composer.py + subtitle.py）
  ├── 5 层合成：背景 → 音符 → 人物 → 字幕 → 标签
  ├── 歌词字幕（高亮当前句 + 灰色其他句）
  └── 输出 MP4（H.264, 1080x1920, 30fps）
```

---

## 常见问题

### Q: RVC 推理失败，提示 `fairseq` 相关错误

确保已安装 fairseq 及其所有依赖。如果 `pip install fairseq` 失败：

```bash
pip install fairseq==0.12.2 --no-deps
pip install hydra-core omegaconf bitarray sacrebleu regex
```

### Q: PyTorch 2.6+ 报错 `Weights only load failed`

需要修改 fairseq 的 `checkpoint_utils.py`，将 `torch.load(f, ...)` 改为 `torch.load(f, ..., weights_only=False)`。

文件位置：`conda环境路径/lib/site-packages/fairseq/checkpoint_utils.py`

### Q: 中文路径导致 faiss 读取 index 失败

代码已自动将模型和索引复制到 RVC-WebUI 的 `assets/weights/` 目录。确保 RVC-WebUI 安装在纯英文路径下（如 `D:\RVC-WebUI`）。

### Q: 人物 PNG 背景没有变透明

代码使用 BFS flood-fill 从图片四边开始去除白色背景（RGB >= 250）。如果角色内部有纯白区域也会被误去除，建议使用带透明通道的 PNG。

### Q: 声音沙哑/不清晰

调整以下参数：
- `pitch_change`: 先设为 `0`，确认基础音质后再微调（建议 ±3 以内）
- `index_rate`: 设为 `0.5` 更清晰，`0.75` 更像原声
- `protect`: 设为 `0.5` 增加防破音保护
- `filter_radius`: 设为 `5-7` 平滑音高

### Q: 视频渲染很慢

- `threads` 参数在 `composer.py` 中设置为 4，可改为 6
- `preset` 参数可改为 `"ultrafast"`（质量稍降，速度提升明显）
- 渲染时间主要取决于 CPU，GPU 主要用于 RVC 推理

### Q: 弹琴模式帧动画太快/太慢

在 `character_config` 中调整 `frame_dur`：
- `0.15` — 很快
- `0.2` — 较快
- `0.3` — 中等
- `0.4` — 较慢（默认）
