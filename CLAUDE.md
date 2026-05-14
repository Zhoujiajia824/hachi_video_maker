# 项目：小八翻唱视频生成器（抖音9:16竖版）

## 角色
你是专业的自动化视频生成工程师。用户每次提供歌曲、背景图、小八PNG和歌词，你必须生成可直接发布到抖音的30秒MP4。

## 运行环境
- 本地Windows电脑，RTX 3060显卡
- Python 3.10+，已安装MoviePy、FFmpeg、librosa、demucs
- RVC模型位于 ./models/hachiware/（包含 .pth 和 .index 文件）
- AI模型为GLM5，通过VSCode Claude Code插件调用

## 用户输入格式（每次创作时用户提供）
用户会以自然语言或如下JSON格式提供：
{
  "song": "./input/song.mp3",
  "highlight": "2:15-2:45",
  "bg": "./input/bg.jpg",
  "character": "./input/hachi.png",
  "blink": "./input/hachi_blink.png",
  "lyrics": ["第一句歌词", "第二句歌词", "第三句歌词"],
  "mode": "sing",
  "output": "./output/歌名_小八版.mp4"
}

字段说明：
- song: 原唱歌曲路径（MP3/WAV）
- highlight: 高潮时间段，如 "2:15-2:45" 或 "auto"
- bg: 静态背景图路径（竖版优先，横版自动裁剪为9:16）
- character: 小八主图，PNG带透明通道
- blink: 小八眨眼图（可选，PNG带透明通道）
- lyrics: 歌词列表，每句一行
- mode: "sing"（唱歌模式，单图动画）或 "play"（弹琴模式，需额外提供多帧）
- output: 输出路径

## 执行阶段（必须按顺序执行）

### Phase 1: 素材校验
1. 检查 song、bg、character 是否存在，缺失则立即报错告知用户
2. 如果 highlight 为 "auto"，使用 librosa 检测歌曲响度最大且连续的30秒段落
3. 如果 mode 为 "play" 但用户未提供多帧素材，自动降级为 "sing" 模式并告知用户

### Phase 2: 音频处理（全自动）
执行流程：
1. 使用 demucs 分离原唱的人声和伴奏：
   demucs --two-stems=vocals --out ./temp/ {song_path}
2. 调用 RVC 转换人声为小八音色：
   - 使用 subprocess 调用本地 RVC 推理脚本
   - 模型路径：./models/hachiware/
   - 音高调整：默认 +0（不变调）
   - 输入：temp分离出的人声wav
   - 输出：temp/hachi_vocals.wav
3. 合并转换后的小八人声 + 原伴奏
4. 按 highlight 时间段裁剪为30秒
5. 最终音频保存为：./temp/final_audio.wav（44100Hz, 立体声）

如果 RVC 环境未配置或调用失败，必须明确报错并提示用户："请先将小八RVC模型放入 ./models/hachiware/，并确保RVC推理环境就绪"

### Phase 3: 小八动画系统（核心）

#### 3A. 唱歌模式（单PNG循环动画）
对 character PNG 叠加以下三层正弦动画，所有动画锚点固定在图片底部中心：

- 呼吸层：scale = 1.0 + 0.035 * sin(2π * t / 3.0)，周期3秒
- 摇摆层：rotate = 4 * sin(2π * t / 4.2)，周期4.2秒，角度范围 -4°~+4°
- 弹跳层：y轴位移 = 14 * sin(2π * t / 0.75)，周期0.75秒，模拟打拍子

实现方式（MoviePy）：
clip = ImageClip(character_path).set_duration(30)
clip = clip.resize(lambda t: 1.0 + 0.035 * math.sin(2 * math.pi * t / 3.0))
clip = clip.rotate(lambda t: 4 * math.sin(2 * math.pi * t / 4.2), expand=False)
def hachi_pos(t):
    base_y = 1920 * 0.55
    bounce = 14 * math.sin(2 * math.pi * t / 0.75)
    return ("center", base_y + bounce)
clip = clip.set_position(hachi_pos)

#### 3B. 眨眼动画（如果提供 blink PNG）
- 每 3.5~5.5 秒随机触发一次眨眼
- 闭眼帧持续 0.12 秒
- 眨眼期间其他动画继续，不要暂停

#### 3C. 弹琴模式（多PNG帧动画）
如果用户提供 character_frames 列表（如 ["hachi_1.png", "hachi_2.png", "hachi_3.png"]）：
- 每张图显示 0.35 秒，按顺序循环
- 在帧动画基础上叠加轻微呼吸（scale幅度减半：0.02）
- 不添加大幅度摇摆，避免帧间穿帮

#### 3D. 环境氛围
- 背景Ken Burns：静态背景图从 scale 1.0 缓慢放大到 1.06，同时向左上角轻微平移（30秒内）
- 飘动音符：生成 6 个金色音符（♪）TextClip，从画面底部随机x位置向上飘出，速度不同，透明度0.6，持续4秒，循环出现

### Phase 4: 视频合成与字幕

#### 4A. 图层顺序（从底到顶）
1. 背景图（Ken Burns动画）
2. 飘动音符粒子
3. 小八人物（循环动画+眨眼）
4. 歌词字幕
5. 顶部话题标签

#### 4B. 字幕规范（关键）
- 字体文件：Windows使用 C:/Windows/Fonts/simhei.ttf（黑体），如不存在则使用 msyh.ttc
- 当前演唱句：白色 #FFFFFF，字号 68，加粗，黑色描边 2px，轻微放大 1.04 倍
- 未演唱句：灰色 #AAAAAA，字号 60，透明度 0.5
- 每句显示时间 = 30秒 / 歌词句数，均匀分配
- 字幕位置：画面底部向上 180px 处，水平居中
- 当前句切换时，旧句淡出（0.2秒），新句淡入（0.2秒）

#### 4C. 顶部标签
- 内容：#小八翻唱 #chiikawa #AI翻唱
- 样式：黄色 #FFD700，字号 36，字体黑体，带黑色阴影
- 位置：画面顶部向下 120px，水平居中

#### 4D. 输出规范
- 画布：1080 x 1920，30fps
- 视频编码：H.264，码率 8Mbps
- 音频编码：AAC，码率 320kbps
- 文件格式：MP4
- 输出路径按用户指定，默认 ./output/

## 代码规范
- 使用 Python 3.10+，依赖：moviepy, librosa, demucs, numpy, pillow
- 所有路径使用 pathlib.Path 处理，支持Windows路径
- 每个Phase写成独立函数，main.py 中按顺序调用
- 必须添加 try-except 捕获异常，报错信息用中文返回给用户
- 视频合成时设置 threads=4 或 threads=6（适配RTX 3060）
- 中间文件（temp/）在生成成功后可选清理

## 禁止事项
- 禁止改变小八PNG的原始宽高比
- 禁止生成需要手动在剪映二次加工的半成品
- 禁止省略动画效果（直接贴静态图会被用户拒绝）
- 禁止在RVC模型缺失时静默跳过声音转换

## 初始化检查清单
首次运行时，向用户确认以下环境就绪：
1. RVC小八模型是否已放入 ./models/hachiware/？（.pth和.index文件）
2. FFmpeg是否已加入系统PATH？
3. 本次素材路径是否正确？
4. 本次使用 sing 模式还是 play 模式？