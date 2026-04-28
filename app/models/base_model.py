from __future__ import annotations

from abc import ABC
from pathlib import Path

import numpy as np


class BaseDenoiseModel(ABC):
    name = "base"
    supports_streaming = False
    supports_file_processing = False

    def estimated_algorithmic_latency_ms(self) -> float:
        return 0.0

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        raise RuntimeError(f"模型 {self.name} 不支持实时帧处理。")

    def prepare_file(self, input_file: Path) -> Path:
        raise RuntimeError(f"模型 {self.name} 不支持文件预处理。")


class PassthroughModel(BaseDenoiseModel):
    name = "none"
    supports_streaming = True
    supports_file_processing = False

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return frame
