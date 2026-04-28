from __future__ import annotations

import subprocess
from pathlib import Path

from app.models.base_model import BaseDenoiseModel


class DeepFilterNetCliModel(BaseDenoiseModel):
    name = "deepfilternet_cli"
    supports_streaming = False
    supports_file_processing = True

    def __init__(self, *, project_root: Path) -> None:
        self.project_root = project_root
        self.binary_path = (
            project_root / "vendor" / "deepfilternet" / "deep-filter.exe"
        )
        self.output_root = project_root / "recordings" / "deepfilternet"

    def prepare_file(self, input_file: Path) -> Path:
        if not self.binary_path.exists():
            raise RuntimeError(
                f"找不到 DeepFilterNet 二进制文件：{self.binary_path}"
            )

        output_dir = self.output_root / input_file.stem
        output_dir.mkdir(parents=True, exist_ok=True)

        command = [
            str(self.binary_path),
            "-D",
            "-o",
            str(output_dir),
            str(input_file),
        ]
        result = subprocess.run(
            command,
            cwd=self.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip() or result.stdout.strip() or "未知错误"
            raise RuntimeError(f"DeepFilterNet 执行失败：{stderr}")

        output_file = output_dir / input_file.name
        if not output_file.exists():
            raise RuntimeError("DeepFilterNet 执行完成，但没有找到输出文件。")
        return output_file
