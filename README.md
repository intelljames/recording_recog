# 通话录音转写（FunASR）

把手机通话录音（两个人）转成带时间戳 + 说话人标签的文本：

`[start-end][speaker] 内容`

本仓库提供一个脚本：`scripts/transcribe_call.py`。

## 适用场景

- 手机通话录音经常是双声道（stereo）：一边在 CH0（左）一边在 CH1（右）。这种情况下，最稳的做法是先拆声道再分别识别。
- 如果你的录音是单声道混音，本脚本目前没有做自动说话人聚类输出（可以后续加 cam++ diarization）。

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

### 2) 生成字幕式 txt（推荐）

输出格式为一行一条：

```text
[00:00:05.140-00:00:13.370][CH0] 那个昨天昨天我不是跟你说...
```

命令：

```bash
python scripts/transcribe_call.py \
  --input "incoming_files/xxx.aac" \
  --out_dir outputs \
  --mode auto \
  --device mps \
  --disable_update \
  --dialogue \
  --subtitle_format txt \
  --skip_full_asr
```

输出文件：

- `outputs/<文件名>.dialogue.txt`

### 3) （可选）生成 SRT/VTT

```bash
python scripts/transcribe_call.py \
  --input "incoming_files/xxx.aac" \
  --out_dir outputs \
  --mode auto \
  --device mps \
  --disable_update \
  --dialogue \
  --subtitle_format srt \
  --skip_full_asr
```

输出文件：

- `outputs/<文件名>.dialogue.srt` 或 `outputs/<文件名>.dialogue.vtt`

## 参数说明（常用）

- `--mode auto`：自动判断声道；stereo 走拆声道流程，非 stereo 则走单声道流程。
- `--device mps`：Apple Silicon 使用 MPS；也可以用 `cpu`。
- `--dialogue`：启用“VAD 分段 -> 分段 ASR -> 按时间输出”的字幕模式。
- `--subtitle_format txt|srt|vtt`：选择输出格式。
- `--skip_full_asr`：只输出字幕，不输出整段 `ch0/ch1` 全文（更省时间、也更符合通话对话场景）。
- `--max_seg_ms`：单条字幕最长时长（默认 15000ms）；长段会切开。
- `--min_seg_ms`：过滤过短的 VAD 段（默认 200ms）。
- `--merge_gap_ms`：同一说话人相邻段间隔小于该值会合并。

## 输出里的说话人是谁？

`CH0/CH1` 对应拆分出来的两个声道。

你可以播放 `outputs/<文件名>.ch0.wav` / `outputs/<文件名>.ch1.wav` 判断哪个是你、哪个是对方，再在后处理时把标签替换为 `我/对方`。

## 隐私提示

通话录音和转写内容通常包含隐私信息：

- 请不要把原始录音或转写结果提交到公共仓库。
- 本仓库已默认忽略 `incoming_files/`、`outputs/`。
