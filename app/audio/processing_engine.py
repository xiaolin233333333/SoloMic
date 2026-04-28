from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from app.models.base_model import BaseDenoiseModel
from app.audio.spectrogram import write_spectrogram_comparison
from app.voiceprint.isolation import VoiceIsolationProcessor


StatusCallback = Callable[[str], None]
LevelCallback = Callable[[float, float], None]
LatencyCallback = Callable[[float], None]
VoiceMatchCallback = Callable[[float, float], None]


@dataclass(slots=True)
class ProcessingConfig:
    source_type: str
    output_device_index: int
    model: BaseDenoiseModel
    input_device_index: int | None = None
    audio_file_path: str | None = None
    sample_rate: int = 48000
    block_size: int = 480
    channels: int = 1
    loop_audio_file: bool = False
    voice_isolation: VoiceIsolationProcessor | None = None


class AudioProcessingEngine:
    def __init__(self) -> None:
        self._input_stream: sd.InputStream | None = None
        self._output_stream: sd.OutputStream | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._running = False
        self._worker_thread: threading.Thread | None = None
        self._status_callback: StatusCallback | None = None
        self._level_callback: LevelCallback | None = None
        self._latency_callback: LatencyCallback | None = None
        self._voice_match_callback: VoiceMatchCallback | None = None
        self._latency_average_ms = 0.0
        self._last_latency_emit = 0.0
        self._capture_lock = threading.Lock()
        self._capture_sample_rate = 48000
        self._capture_max_samples = 48000 * 8
        self._capture_input: list[np.ndarray] = []
        self._capture_output: list[np.ndarray] = []
        self._capture_input_samples = 0
        self._capture_output_samples = 0

    @property
    def is_running(self) -> bool:
        return self._running

    def start(
        self,
        config: ProcessingConfig,
        *,
        on_status: StatusCallback | None = None,
        on_levels: LevelCallback | None = None,
        on_latency: LatencyCallback | None = None,
        on_voice_match: VoiceMatchCallback | None = None,
    ) -> None:
        if self._running:
            raise RuntimeError("处理引擎已经在运行。")

        self._queue = queue.Queue(maxsize=64)
        self._status_callback = on_status
        self._level_callback = on_levels
        self._latency_callback = on_latency
        self._voice_match_callback = on_voice_match
        self._latency_average_ms = 0.0
        self._last_latency_emit = 0.0
        self._reset_capture(config.sample_rate)
        self._running = True

        if config.source_type == "microphone":
            self._start_microphone_mode(config)
            return

        if config.source_type == "audio_file":
            self._start_audio_file_mode(config)
            return

        self._running = False
        raise RuntimeError(f"未知输入来源：{config.source_type}")

    def stop(self) -> None:
        if not self._running:
            return

        self._running = False

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None

        if self._input_stream is not None:
            self._input_stream.stop()
            self._input_stream.close()
            self._input_stream = None

        if self._output_stream is not None:
            self._output_stream.stop()
            self._output_stream.close()
            self._output_stream = None

        self._emit_status("处理引擎已停止。")

    def _start_microphone_mode(self, config: ProcessingConfig) -> None:
        if config.input_device_index is None:
            self._running = False
            raise RuntimeError("麦克风模式缺少输入设备。")
        if not config.model.supports_streaming:
            self._running = False
            raise RuntimeError("当前模型后端不支持实时麦克风流，请切换到“无模型”或改用音频文件输入。")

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
        self._worker_thread = threading.Thread(
            target=self._microphone_loop,
            args=(config,),
            daemon=True,
            name="solomic-mic-worker",
        )
        self._output_stream.start()
        self._input_stream.start()
        self._worker_thread.start()
        self._emit_status("麦克风处理链路已启动。")

    def _start_audio_file_mode(self, config: ProcessingConfig) -> None:
        if not config.audio_file_path:
            self._running = False
            raise RuntimeError("音频文件模式缺少输入文件。")

        source_file = Path(config.audio_file_path)
        if not source_file.exists():
            self._running = False
            raise RuntimeError(f"找不到音频文件：{source_file}")

        playback_file = source_file
        if config.model.supports_file_processing:
            self._emit_status("正在执行模型文件处理，请稍候...")
            playback_file = config.model.prepare_file(source_file)
            self._emit_status(f"模型处理完成，输出文件：{playback_file}")
        elif not config.model.supports_streaming:
            self._running = False
            raise RuntimeError("当前模型既不支持流式处理，也不支持文件处理。")

        with sf.SoundFile(str(playback_file)) as audio_info:
            playback_samplerate = int(audio_info.samplerate)

        self._output_stream = sd.OutputStream(
            device=config.output_device_index,
            channels=1,
            samplerate=playback_samplerate,
            blocksize=config.block_size,
            dtype="float32",
        )
        self._worker_thread = threading.Thread(
            target=self._audio_file_loop,
            args=(config, playback_file, playback_samplerate),
            daemon=True,
            name="solomic-file-worker",
        )
        self._output_stream.start()
        self._worker_thread.start()
        self._emit_status("音频文件处理链路已启动。")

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
            self._level_callback(self._rms(frame), -1.0)

    def _microphone_loop(self, config: ProcessingConfig) -> None:
        assert self._output_stream is not None
        silence = np.zeros((config.block_size, config.channels), dtype=np.float32)

        while self._running:
            try:
                frame = self._queue.get(timeout=0.2)
            except queue.Empty:
                frame = silence

            start = time.perf_counter()
            processed = config.model.process_frame(frame)
            if config.voice_isolation is not None:
                processed = config.voice_isolation.process(processed)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._append_capture(frame, processed)
            self._emit_latency(config, elapsed_ms)

            try:
                self._output_stream.write(processed)
            except Exception as exc:  # pragma: no cover
                self._emit_status(f"输出流错误：{exc}")
                self._running = False
                break

            if self._level_callback is not None:
                self._level_callback(-1.0, self._rms(processed))

    def _audio_file_loop(
        self,
        config: ProcessingConfig,
        playback_file: Path,
        playback_samplerate: int,
    ) -> None:
        assert self._output_stream is not None

        while self._running:
            with sf.SoundFile(str(playback_file)) as audio_file:
                self._emit_status(
                    f"正在播放文件：{playback_file.name} | 采样率={playback_samplerate}"
                )
                while self._running:
                    frame = audio_file.read(
                        frames=config.block_size,
                        dtype="float32",
                        always_2d=True,
                    )
                    if frame.size == 0:
                        break

                    mono_frame = self._to_mono(frame)
                    if mono_frame.shape[0] < config.block_size:
                        mono_frame = self._pad_frame(mono_frame, config.block_size)

                    if config.model.supports_streaming and not config.model.supports_file_processing:
                        start = time.perf_counter()
                        output_frame = config.model.process_frame(mono_frame)
                        if config.voice_isolation is not None:
                            output_frame = config.voice_isolation.process(output_frame)
                        elapsed_ms = (time.perf_counter() - start) * 1000.0
                    else:
                        output_frame = mono_frame
                        elapsed_ms = 0.0
                    self._append_capture(mono_frame, output_frame)
                    self._emit_latency(config, elapsed_ms)

                    try:
                        self._output_stream.write(output_frame)
                    except Exception as exc:  # pragma: no cover
                        self._emit_status(f"输出流错误：{exc}")
                        self._running = False
                        return

                    if self._level_callback is not None:
                        self._level_callback(
                            self._rms(mono_frame),
                            self._rms(output_frame),
                        )

            if not config.loop_audio_file:
                self._emit_status("音频文件播放结束。")
                self._running = False
                return

            self._emit_status("音频文件已到结尾，准备循环播放。")

    def _emit_status(self, message: str) -> None:
        if self._status_callback is not None:
            self._status_callback(message)

    def emit_voice_match(self, similarity: float, gain: float) -> None:
        if self._voice_match_callback is not None:
            self._voice_match_callback(similarity, gain)

    def _emit_latency(self, config: ProcessingConfig, process_ms: float) -> None:
        if self._latency_callback is None:
            return

        if self._latency_average_ms <= 0:
            self._latency_average_ms = process_ms
        else:
            self._latency_average_ms = (
                self._latency_average_ms * 0.9 + process_ms * 0.1
            )

        now = time.perf_counter()
        if now - self._last_latency_emit < 0.4:
            return
        self._last_latency_emit = now

        block_ms = 1000.0 * config.block_size / config.sample_rate
        queue_ms = self._queue.qsize() * block_ms
        model_ms = config.model.estimated_algorithmic_latency_ms()
        estimated_ms = model_ms + block_ms + queue_ms + self._latency_average_ms
        self._latency_callback(estimated_ms)

    def export_spectrogram_comparison(self, output_dir: Path) -> Path:
        input_audio, output_audio, sample_rate = self.recent_audio()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"solomic_spectrogram_{timestamp}.png"
        write_spectrogram_comparison(
            input_audio=input_audio,
            output_audio=output_audio,
            sample_rate=sample_rate,
            output_path=output_path,
        )
        return output_path

    def recent_audio(self, seconds: float = 8.0) -> tuple[np.ndarray, np.ndarray, int]:
        with self._capture_lock:
            input_audio = self._join_tail(
                self._capture_input,
                max_samples=int(self._capture_sample_rate * seconds),
            )
            output_audio = self._join_tail(
                self._capture_output,
                max_samples=int(self._capture_sample_rate * seconds),
            )
            return input_audio, output_audio, self._capture_sample_rate

    def _reset_capture(self, sample_rate: int) -> None:
        with self._capture_lock:
            self._capture_sample_rate = sample_rate
            self._capture_max_samples = sample_rate * 8
            self._capture_input = []
            self._capture_output = []
            self._capture_input_samples = 0
            self._capture_output_samples = 0

    def _append_capture(self, input_frame: np.ndarray, output_frame: np.ndarray) -> None:
        input_mono = self._to_mono(input_frame).reshape(-1).astype(np.float32, copy=True)
        output_mono = self._to_mono(output_frame).reshape(-1).astype(np.float32, copy=True)
        with self._capture_lock:
            self._capture_input.append(input_mono)
            self._capture_output.append(output_mono)
            self._capture_input_samples += input_mono.size
            self._capture_output_samples += output_mono.size
            self._trim_capture()

    def _trim_capture(self) -> None:
        while self._capture_input_samples > self._capture_max_samples and self._capture_input:
            removed = self._capture_input.pop(0)
            self._capture_input_samples -= removed.size
        while self._capture_output_samples > self._capture_max_samples and self._capture_output:
            removed = self._capture_output.pop(0)
            self._capture_output_samples -= removed.size

    @staticmethod
    def _join_tail(chunks: list[np.ndarray], *, max_samples: int) -> np.ndarray:
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks)
        if audio.size > max_samples:
            audio = audio[-max_samples:]
        return audio.astype(np.float32, copy=False)

    @staticmethod
    def _rms(frame: np.ndarray) -> float:
        if frame.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(frame))))

    @staticmethod
    def _to_mono(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            return frame.reshape(-1, 1)
        if frame.shape[1] == 1:
            return frame
        mono = np.mean(frame, axis=1, keepdims=True)
        return mono.astype(np.float32, copy=False)

    @staticmethod
    def _pad_frame(frame: np.ndarray, target_size: int) -> np.ndarray:
        if frame.shape[0] >= target_size:
            return frame
        pad_rows = target_size - frame.shape[0]
        padding = np.zeros((pad_rows, frame.shape[1]), dtype=np.float32)
        return np.vstack([frame, padding])
