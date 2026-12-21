# SoloMic

![Source Available](https://img.shields.io/badge/license-Source%20Available-orange) ![No Anthropic](https://img.shields.io/badge/Anthropic-No%20Rights%20Granted-red) ![No Claude Training](https://img.shields.io/badge/Claude%20Training-Prohibited-red)

## Overview | 项目简介

SoloMic is a Windows desktop app for microphone processing, repeatable audio-file testing, and experimental real-time denoising.

SoloMic 是一个面向 Windows 的桌面程序，用于麦克风处理、固定音频样本测试，以及实验性的实时降噪。

For the source-available statement, attribution list, privacy scope, and third-party dependency origins, see `SOURCE_AVAILABLE_STATEMENT_zh.md`.

有限开源（源码可见）声明、出处标注、隐私范围和第三方依赖来源请查看 `SOURCE_AVAILABLE_STATEMENT_zh.md`。

## Current Scope | 当前范围

- microphone passthrough for loopback testing
- 麦克风直通，用于回路测试
- audio file playback with optional loop
- 音频文件播放与循环播放
- DeepFilterNet file enhancement through the official `deep-filter.exe`
- 通过官方 `deep-filter.exe` 进行 DeepFilterNet 文件增强
- basic real-time denoising
- 基础实时降噪
- experimental real-time DeepFilterNet
- 实验性实时 DeepFilterNet
- quality-first buffered real-time DeepFilterNet
- 质量优先的缓冲式实时 DeepFilterNet
- experimental voiceprint isolation on top of DeepFilterNet
- 基于 DeepFilterNet 的实验性声纹隔离

## Runtime | 运行环境

The app now prefers `.venv311` because the official DeepFilterNet Python binding works cleanly on Python 3.11 for Windows.

程序现在优先使用 `.venv311`，因为官方 DeepFilterNet Python 绑定在 Windows + Python 3.11 上更稳定。

Recommended launcher:

推荐启动方式：

- `start_solomic.cmd`
- `start_solomic_debug.cmd` when you need to see errors
- 出错时用 `start_solomic_debug.cmd` 查看报错
- `install_ai_deps.cmd` installs optional CUDA/SpeechBrain dependencies for voiceprint isolation
- `install_ai_deps.cmd` 用于安装可选的 CUDA/SpeechBrain 声纹隔离依赖

Local-only files such as `config.json`, recordings, voice profiles, virtual environments, caches, and model checkpoints are ignored by Git.

`config.json`、录音、声纹 profile、虚拟环境、缓存和模型 checkpoint 等本机文件不会提交到 Git。

## Model Modes | 模型模式

- `无模型（直通）`: no processing, useful for checking the audio route.
- `无模型（直通）`：不做处理，用来确认音频链路。
- `实时基础降噪`: lightweight real-time denoising, lower quality but fast.
- `实时基础降噪`：轻量实时降噪，效果弱一些，但启动快。
- `DeepFilterNet（实时实验）`: real-time DeepFilterNet inside the microphone stream.
- `DeepFilterNet（实时实验）`：把 DeepFilterNet 接入麦克风实时流。
- `DeepFilterNet（质量优先）`: buffered real-time DeepFilterNet with about 200 ms latency, official `enhance()` path, attenuation limiting, and loudness compensation.
- `DeepFilterNet（质量优先）`：约 200 ms 延迟的缓冲式实时 DeepFilterNet，优先改善人声发闷、电音和输出音量偏小。
- `声纹隔离`: optional post-processing that compares live speech with your enrolled voiceprint and attenuates non-target speakers.
- `声纹隔离`：可选后处理，会比对实时人声和已录入声纹，并压低非目标说话人。
- `DeepFilterNet（二进制文件模式）`: strongest file-based enhancement through `deep-filter.exe`.
- `DeepFilterNet（二进制文件模式）`：通过 `deep-filter.exe` 处理整段文件，效果最接近官方文件处理。

`deep-filter.exe` is not committed to this repository. See `NOTICE_THIRD_PARTY.md` and `vendor/deepfilternet/README.md`.

`deep-filter.exe` 不会提交到本仓库。请查看 `NOTICE_THIRD_PARTY.md` 和 `vendor/deepfilternet/README.md`。

## Recommended Real-Time Settings | 实时推荐设置

- sample rate: `48000`
- 采样率：`48000`
- block size: `480`
- 块大小：`480`
- DeepFilterNet realtime strength: start with `100%`
- DeepFilterNet 实时强度：先从 `100%` 开始
- DeepFilterNet quality-first strength: start with `70%` to `85%`
- DeepFilterNet 质量优先强度：建议先从 `70%` 到 `85%` 试起

## Project Structure | 项目结构

```text
SoloMic/
├─ main.py
├─ recorder_main.py
├─ requirements.txt
├─ requirements-ai.txt
├─ install_ai_deps.cmd
├─ start_solomic.cmd
├─ start_solomic_debug.cmd
├─ start_raw_recorder.cmd
├─ app/
│  ├─ audio/
│  │  ├─ device_manager.py
│  │  └─ processing_engine.py
│  ├─ config/
│  │  └─ models.py
│  ├─ models/
│  │  ├─ base_model.py
│  │  ├─ deepfilternet_cli.py
│  │  ├─ deepfilternet_realtime.py
│  │  ├─ realtime_denoise.py
│  │  └─ factory.py
│  ├─ recorder/
│  ├─ ui/
│  │  └─ main_window.py
│  ├─ voiceprint/
│  │  ├─ embedder.py
│  │  ├─ isolation.py
│  │  ├─ profile.py
│  │  ├─ recorder.py
│  │  └─ vad.py
│  └─ utils/
├─ tools/
│  └─ tse_lab/
├─ vendor/
│  └─ deepfilternet/
├─ voice_profiles/
├─ recordings/
├─ raw_recordings/
├─ logs/
├─ PROJECT_STRUCTURE_zh.txt
├─ NEXT_STEPS_zh.txt
└─ NIGHTLY_REPORT_zh.txt
```

## Notes | 说明

DeepFilterNet realtime mode is experimental. It is already wired into the live microphone path, but latency and stability may still need tuning after real listening tests.

DeepFilterNet 实时模式现在已经接入麦克风实时链路，但仍然属于实验功能。后面还需要根据真实试听继续调延迟和稳定性。

## License | 许可证：有限开源（源码可见）

**This project is source-available, not open source.** It is no longer distributed under the MIT License. **No rights are granted to Anthropic, and any use of this project to train, improve, evaluate, or develop any Claude model is prohibited**, including dataset collection, ingestion, fine-tuning, distillation, synthetic-data generation, and evaluation for model development. See [`LICENSE`](LICENSE) for the full terms.

**本项目为有限开源（源码可见），不是开源软件**，不再以 MIT 许可证发布。**本项目不向 Anthropic 授予任何权利，严禁将本项目用于训练、改进、评测或开发任何 Claude 模型**，包括数据集收集、摄入、微调、蒸馏、合成数据生成，以及为模型开发而进行的评测。完整条款见 [`LICENSE`](LICENSE)。
