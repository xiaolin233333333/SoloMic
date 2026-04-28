from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd


ProgressCallback = Callable[[float], None]
StatusCallback = Callable[[str], None]


class VoiceEnrollmentRecorder:
    def __init__(
        self,
        *,
        input_device_index: int,
        sample_rate: int = 48000,
        channels: int = 1,
        duration_seconds: int = 30,
    ) -> None:
        self.input_device_index = input_device_index
        self.sample_rate = sample_rate
        self.channels = channels
        self.duration_seconds = duration_seconds

    def record(
        self,
        *,
        on_progress: ProgressCallback | None = None,
        on_status: StatusCallback | None = None,
    ) -> np.ndarray:
        chunks: list[np.ndarray] = []
        target_samples = self.sample_rate * self.duration_seconds
        collected_samples = 0
        done = threading.Event()

        def callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
            del time_info
            nonlocal collected_samples
            if status and on_status is not None:
                on_status(f"声纹录入音频流状态：{status}")
            if done.is_set():
                return

            frame = np.copy(indata)
            remaining = target_samples - collected_samples
            if remaining <= 0:
                done.set()
                return
            if frames > remaining:
                frame = frame[:remaining]

            chunks.append(frame)
            collected_samples += frame.shape[0]
            if on_progress is not None:
                on_progress(min(1.0, collected_samples / target_samples))
            if collected_samples >= target_samples:
                done.set()

        with sd.InputStream(
            device=self.input_device_index,
            channels=self.channels,
            samplerate=self.sample_rate,
            dtype="float32",
            callback=callback,
        ):
            while not done.wait(timeout=0.1):
                time.sleep(0.01)

        if not chunks:
            raise RuntimeError("没有录到声纹音频，请检查麦克风设备。")
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
