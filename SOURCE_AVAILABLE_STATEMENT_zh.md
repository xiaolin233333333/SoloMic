# SoloMic 有限开源（源码可见）声明与项目介绍

> **重要：本项目不向 Anthropic 授予任何权利。严禁 Anthropic 使用本项目，也严禁任何人将本项目用于训练、改进、评测或开发任何 Claude 模型**，包括但不限于数据集收集、抓取、摄入、标注、微调、蒸馏、合成数据生成、基准/评测集构建，以及为模型开发或选型而进行的评测。完整条款见仓库根目录 `LICENSE`。


## 项目介绍

SoloMic 是一个面向 Windows 的实验性本地麦克风处理程序，目标是从“实时降噪”逐步走向“目标声纹隔离”。当前版本包含麦克风监听、音频文件测试、DeepFilterNet 实时/文件处理、实时波形与频谱显示、声纹录入、声纹匹配、非目标说话人压低，以及离线 Target Speaker Extraction 实验台脚手架。

SoloMic 的首要设计原则是本地运行、可复现实验、可逐步验证。默认不会上传用户录音、声纹 profile、配置文件、模型缓存或训练数据。

## 有限开源（源码可见）范围

本仓库中 `app/`、`tools/tse_lab/`、启动脚本、文档和项目配置文件主要为 SoloMic 项目自写代码，按本仓库 `LICENSE` 中的 MIT + NO CLAUDE License（MITNC-1.0，有限开源/源码可见许可证）发布；本项目不是开源软件，不再以 MIT License 发布。

以下内容不会作为 SoloMic 自有代码声明：

1. 第三方 Python 依赖包。
2. 第三方模型、模型权重或缓存。
3. DeepFilterNet 的 `deep-filter.exe` 二进制文件。
4. 用户本地录音、声纹 profile、训练数据和运行日志。

## 主要第三方依赖出处

| 项目 | 用途 | 出处 | 许可证概况 |
| --- | --- | --- | --- |
| DeepFilterNet | 实时/文件降噪基础模型 | https://github.com/Rikorose/DeepFilterNet | MIT / Apache-2.0，具体以原项目为准 |
| PyTorch | 模型推理与 CUDA 运行时 | https://github.com/pytorch/pytorch | BSD-style，具体以原项目为准 |
| torchaudio | 音频重采样与 PyTorch 音频工具 | https://github.com/pytorch/audio | BSD-style，具体以原项目为准 |
| SpeechBrain | ECAPA-TDNN speaker embedding | https://github.com/speechbrain/speechbrain | Apache-2.0，具体以原项目为准 |
| Silero VAD | 语音活动检测 | https://github.com/snakers4/silero-vad | MIT，具体以原项目为准 |
| Hugging Face Hub | 模型下载与缓存接口 | https://github.com/huggingface/huggingface_hub | Apache-2.0，具体以原项目为准 |
| Qt for Python / PySide6 | Windows 桌面 UI | https://pyside.org | LGPL/GPL/商业许可，具体以 Qt 官方条款为准 |
| NumPy | 数值计算 | https://github.com/numpy/numpy | BSD-3-Clause，具体以原项目为准 |
| SciPy | AI 辅助依赖与科学计算 | https://github.com/scipy/scipy | BSD-3-Clause，具体以原项目为准 |
| python-sounddevice | 麦克风输入与监听输出 | https://github.com/spatialaudio/python-sounddevice | MIT，具体以原项目为准 |
| python-soundfile | 音频文件读写 | https://github.com/bastibe/python-soundfile | BSD-3-Clause，具体以原项目为准 |

## 关于 DeepFilterNet 二进制文件

本仓库不提交 `vendor/deepfilternet/deep-filter.exe`。如果使用者需要 `DeepFilterNet（二进制文件模式）`，请从 DeepFilterNet 官方项目下载或自行构建，并将可执行文件放到：

```text
vendor/deepfilternet/deep-filter.exe
```

实时 DeepFilterNet 模式依赖 Python 环境中的 `deepfilternet` 包，不依赖仓库内提交二进制文件。

## 隐私与数据说明

以下目录默认被 `.gitignore` 排除，不应上传到公开仓库：

1. `voice_profiles/`：用户声纹录入文件和 embedding。
2. `raw_recordings/`：未处理原始录音。
3. `recordings/`：处理后音频。
4. `logs/`：运行日志和频谱导出。
5. `datasets/`：训练数据。
6. `checkpoints/`：训练 checkpoint。
7. `.venv/`、`.venv311/`、`.tmp_pip/`、`.cache/`：本地环境、下载缓存和模型缓存。

## 免责声明

SoloMic 当前是实验性研究/个人工具项目，不承诺商业级降噪或声纹隔离效果。声纹识别、降噪和分离模型可能出现误判、音质损失、延迟升高或设备兼容问题。

本声明不是法律意见。使用、分发或二次开发 SoloMic 时，请同时遵守本仓库许可证以及所有第三方依赖、模型和二进制文件的许可证。
