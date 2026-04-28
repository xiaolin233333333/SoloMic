# Third-Party Notice | 第三方说明

SoloMic uses optional third-party AI/audio components. Each dependency keeps its own license.

SoloMic 使用若干可选第三方 AI/音频组件。每个依赖仍遵循其自身许可证。

For the full Chinese open-source statement and attribution table, see `OPEN_SOURCE_STATEMENT_zh.md`.

完整中文开源声明和出处表请查看 `OPEN_SOURCE_STATEMENT_zh.md`。

## DeepFilterNet

The repository does not include `deep-filter.exe`.

本仓库默认不包含 `deep-filter.exe` 二进制文件。

If you need `DeepFilterNet（二进制文件模式）`, place the executable here:

如果需要使用 `DeepFilterNet（二进制文件模式）`，请把可执行文件放到：

```text
vendor/deepfilternet/deep-filter.exe
```

Real-time DeepFilterNet modes use the Python dependency installed in the local environment.

实时 DeepFilterNet 模式使用本地 Python 环境中的依赖。

## AI Dependencies

Optional voiceprint isolation dependencies are listed in `requirements-ai.txt` and installed by `install_ai_deps.cmd`.

可选声纹隔离依赖写在 `requirements-ai.txt` 中，可通过 `install_ai_deps.cmd` 安装。
