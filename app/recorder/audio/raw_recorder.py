from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
import queue
import threading

import numpy as np
import sounddevice as sd
import soundfile as sf


StatusCallback = Callable[[str], None]
LevelCallback = Callable[[float], None]


@dataclass(slots=True)
class RawRecorderConfig:
    input_device_index: int
    sample_rate: int = 48000
    channels: int = 1
    subtype: str = "PCM_16"


class RawAudioRecorder:
    def __init__(self, *, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._stream: sd.InputStream | None = None
        self._writer_thread: threading.Thread | None = None
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=256)
        self._running = False
        self._status_callback: StatusCallback | None = None
        self._level_callback: LevelCallback | None = None
        self._current_output_file: Path | None = None

    @property
    def is_recording(self) -> bool:
        return self._running

    @property
    def current_output_file(self) -> Path | None:
        return self._current_output_file

    def start(
        self,
        config: RawRecorderConfig,
        *,
        on_status: StatusCallback | None = None,
        on_level: LevelCallback | None = None,
    ) -> Path:
        if self._running:
            raise RuntimeError("录音器已经在运行。")

        self._status_callback = on_status
        self._level_callback = on_level
        self._queue = queue.Queue(maxsize=256)

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._current_output_file = self.output_dir / f"raw_recording_{timestamp}.wav"

        self._running = True
        self._writer_thread = threading.Thread(
            target=self._writer_loop,
            args=(config, self._current_output_file),
            daemon=True,
            name="solomic-raw-recorder-writer",
        )
        self._writer_thread.start()

        self._stream = sd.InputStream(
            device=config.input_device_index,
            channels=config.channels,
            samplerate=config.sample_rate,
            dtype="float32",
            callback=self._input_callback,
        )
        self._stream.start()
        self._emit_status(f"开始录制：{self._current_output_file}")
        return self._current_output_file

    def stop(self) -> None:
        if not self._running:
            return

        self._running = False

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        self._queue.put(None)
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=5.0)
            self._writer_thread = None

        self._emit_status("录制已停止。")

    def _input_callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self._emit_status(f"输入流状态：{status}")

        if not self._running:
            return

        frame = np.copy(indata)
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            self._emit_status("录音缓存队列已满，当前音频帧被丢弃。")

        if self._level_callback is not None:
            self._level_callback(self._rms(frame))

    def _writer_loop(self, config: RawRecorderConfig, output_file: Path) -> None:
        with sf.SoundFile(
            str(output_file),
            mode="w",
            samplerate=config.sample_rate,
            channels=config.channels,
            subtype=config.subtype,
        ) as audio_file:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                audio_file.write(item)

    def _emit_status(self, message: str) -> None:
        if self._status_callback is not None:
            self._status_callback(message)

    @staticmethod
    def _rms(frame: np.ndarray) -> float:
        if frame.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(frame))))
