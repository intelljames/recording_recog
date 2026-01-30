# 通话录音转写（FunASR）

把手机通话录音（两个人）转成带时间戳 + 说话人标签的文本：

`[start-end][speaker] 内容`

本仓库提供一个脚本：`scripts/transcribe_call.py`。

## 适用场景

- 手机通话录音经常是双声道（stereo）：一边在 CH0（左）一边在 CH1（右）。这种情况下，最稳的做法是先拆声道再分别识别。
- 如果你的录音是单声道混音（mono），脚本支持用 `cam++` 做说话人 embedding + 聚类，输出 `SPK0/SPK1/...`（见下文 `--num_speakers`）。

## 依赖

- Python 3.8+
- FunASR（已通过 `pip install funasr` 安装）
- PyTorch（Apple Silicon 推荐用 MPS）
- ffmpeg（用于从 aac/m4a/mp3 转 wav 及拆声道）

## 安装示例（Apple Silicon / MPS）

以下命令在 conda 环境中更常见（仅示例，你也可以用 venv）：

```bash
conda create -n funasr python=3.12 -y
conda activate funasr

python -m pip install -U funasr
python -m pip install -U torch torchaudio

# 可选：ModelScope/HF
python -m pip install -U modelscope huggingface_hub

# macOS 安装 ffmpeg（Homebrew）
brew install ffmpeg
```

验证：

```bash
python -c "import torch; print('mps', torch.backends.mps.is_available())"
python -c "import funasr; print('funasr ok')"
ffmpeg -version
```

## 用法

### 1) 准备录音文件

把录音放到任意位置，例如：

```text
incoming_files/xxx.aac
```

提示：`incoming_files/` 和 `outputs/` 默认已加入 `.gitignore`，不会上传到 GitHub（避免隐私泄露）。

### 2) 生成对话稿 txt（推荐）

输出格式为一行一条（尽量统一 stereo/mono 两种输入）：

```text
[00:00:05.140-00:00:13.370][CH0] 那个昨天昨天我不是跟你说...
[00:00:06.120-00:00:06.730][CH1] 不知道
```

命令（AAC/MP3 都支持，会自动判断 stereo/mono）：

```bash
python scripts/transcribe_call.py \
  --input "incoming_files/xxx.aac" \
  --out_dir outputs \
  --mode auto \
  --device mps \
  --disable_update \
  --skip_full_asr
```

输出文件：

- `outputs/<文件名>.dialogue.txt`

## 批量转写（指定目录）

`--input` 也可以直接给一个目录，脚本会把目录下的音频文件逐个处理；并且会在 `outputs/` 下为每个输入文件创建一个同名子目录。

示例：

```bash
python scripts/transcribe_call.py \
  --input "incoming_files" \
  --out_dir outputs \
  --recursive \
  --mode auto \
  --device mps \
  --disable_update \
  --skip_full_asr
```

输出示例：

```text
outputs/
  xxx/
    xxx.dialogue.txt
  yyy/
    yyy.dialogue.txt
```

## 单声道通话录音如何区分两个人？

如果你的通话录音是单声道（mono，常见于系统通话录音），脚本可以用 `cam++` 的说话人 embedding + 聚类来做简单的说话人分离（diarization）。

启用示例（两个人）：

```bash
python scripts/transcribe_call.py \
  --input "incoming_files/xxx.mp3" \
  --out_dir outputs \
  --mode auto \
  --device mps \
  --disable_update \
  --skip_full_asr \
  --num_speakers 2 \
  --spk_device cpu
```

说明：

- 输出里会出现 `[SPK0]`、`[SPK1]` 标签。
- 这类 diarization 对“重叠说话/背景噪声”会差一些，但对一般两人轮流说话的通话录音通常可用。

## 参数说明（常用）

- `--mode auto`：自动判断声道；stereo 走拆声道流程，非 stereo 则走单声道流程。
- `--device mps`：Apple Silicon 使用 MPS；也可以用 `cpu`。
- `--dialogue`：启用“VAD 分段 -> 分段 ASR -> 按时间输出”的对话稿模式。
- `--max_seg_ms`：单条最长时长（默认 15000ms）；长段会切开。
- `--min_seg_ms`：过滤过短的 VAD 段（默认 200ms）。
- `--merge_gap_ms`：同一说话人相邻段间隔小于该值会合并。

## 输出里的说话人是谁？

`CH0/CH1` 对应拆分出来的两个声道。

你可以播放 `outputs/<文件名>.ch0.wav` / `outputs/<文件名>.ch1.wav` 判断哪个是你、哪个是对方，再在后处理时把标签替换为 `我/对方`。

## 隐私提示

通话录音和转写内容通常包含隐私信息：

- 请不要把原始录音或转写结果提交到公共仓库。
- 本仓库已默认忽略 `incoming_files/`、`outputs/`。
