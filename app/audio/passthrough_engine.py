from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd


StatusCallback = Callable[[str], None]
LevelCallback = Callable[[float, float], None]


@dataclass(slots=True)
class PassthroughConfig:
    input_device_index: int
    output_device_index: int
    sample_rate: int = 48000
    block_size: int = 480
    channels: int = 1


class AudioPassthroughEngine:
    def __init__(self) -> None:
        self._input_stream: sd.InputStream | None = None
        self._output_stream: sd.OutputStream | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._running = False
        self._worker_thread: threading.Thread | None = None
        self._status_callback: StatusCallback | None = None
        self._level_callback: LevelCallback | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def start(
        self,
        config: PassthroughConfig,
        *,
        on_status: StatusCallback | None = None,
        on_levels: LevelCallback | None = None,
    ) -> None:
        if self._running:
            raise RuntimeError("Audio passthrough is already running.")

        self._queue = queue.Queue(maxsize=64)
        self._status_callback = on_status
        self._level_callback = on_levels

        self._input_stream = sd.InputStream(
            device=config.input_device_index,
            channels=config.channels,
            samplerate=config.sample_rate,
            blocksize=config.block_size,
            dtype="float32",
            callback=self._input_callback,
        )
        self._output_stream = sd.OutputStream(
            device=config.output_device_index,
            channels=config.channels,
            samplerate=config.sample_rate,
            blocksize=config.block_size,
            dtype="float32",
        )

        self._running = True
        self._worker_thread = threading.Thread(
            target=self._process_loop,
            args=(config,),
            daemon=True,
            name="solomic-audio-worker",
        )

        self._output_stream.start()
        self._input_stream.start()
        self._worker_thread.start()
        self._emit_status("音频直通已启动。")

    def stop(self) -> None:
        if not self._running:
            return

        self._running = False

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

        if self._input_stream is not None:
            self._input_stream.stop()
            self._input_stream.close()
            self._input_stream = None

        if self._output_stream is not None:
            self._output_stream.stop()
            self._output_stream.close()
            self._output_stream = None

        self._emit_status("音频直通已停止。")

    def _input_callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self._emit_status(f"输入流状态：{status}")

        if not self._running:
            return

        frame = np.copy(indata)
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            self._emit_status("音频队列已满，当前输入帧被丢弃。")

        if self._level_callback is not None:
            input_level = self._rms(frame)
            self._level_callback(input_level, -1.0)

    def _process_loop(self, config: PassthroughConfig) -> None:
        assert self._output_stream is not None

        silence = np.zeros((config.block_size, config.channels), dtype=np.float32)

        while self._running:
            try:
                frame = self._queue.get(timeout=0.2)
            except queue.Empty:
                frame = silence

            try:
                self._output_stream.write(frame)
            except Exception as exc:  # pragma: no cover - hardware/runtime dependent
                self._emit_status(f"输出流错误：{exc}")
                self._running = False
                break

            if self._level_callback is not None:
                output_level = self._rms(frame)
                self._level_callback(-1.0, output_level)

            time.sleep(0.0)

    def _emit_status(self, message: str) -> None:
        if self._status_callback is not None:
            self._status_callback(message)

    @staticmethod
    def _rms(frame: np.ndarray) -> float:
        if frame.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(frame))))
