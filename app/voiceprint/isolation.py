from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable

import numpy as np

from app.voiceprint.embedder import SpeakerEmbedder, cosine_similarity
from app.voiceprint.vad import VoiceActivityDetector


MatchCallback = Callable[[float, float], None]
StatusCallback = Callable[[str], None]


@dataclass(slots=True)
class VoiceIsolationSettings:
    enabled: bool = False
    high_threshold: float = 0.65
    low_threshold: float = 0.45
    non_target_gain: float = 0.18
    smoothing: float = 0.16
    analysis_interval_seconds: float = 0.75
    analysis_window_seconds: float = 2.0


class VoiceIsolationProcessor:
    def __init__(
        self,
        *,
        target_embedding: np.ndarray,
        embedder: SpeakerEmbedder,
        settings: VoiceIsolationSettings,
        sample_rate: int,
        on_match: MatchCallback | None = None,
        on_status: StatusCallback | None = None,
    ) -> None:
        self.target_embedding = np.asarray(target_embedding, dtype=np.float32)
        self.embedder = embedder
        self.settings = settings
        self.sample_rate = sample_rate
        self.on_match = on_match
        self.on_status = on_status

        self._lock = threading.Lock()
        self._audio_buffer = np.zeros(0, dtype=np.float32)
        self._max_samples = int(sample_rate * max(3.0, settings.analysis_window_seconds + 1.0))
        self._last_analysis = 0.0
        self._analysis_running = False
        self._similarity = 0.0
        self._target_gain = 1.0
        self._vad = VoiceActivityDetector()

    @property
    def similarity(self) -> float:
        return self._similarity

    @property
    def target_gain(self) -> float:
        return self._target_gain

    def process(self, frame: np.ndarray) -> np.ndarray:
        if not self.settings.enabled:
            return frame

        mono = self._to_mono(frame)
        self._append_audio(mono[:, 0])
        self._maybe_start_analysis()

        desired_gain = self._gain_from_similarity(self._similarity)
        smoothing = np.clip(self.settings.smoothing, 0.01, 1.0)
        self._target_gain = (
            self._target_gain * (1.0 - smoothing) + desired_gain * smoothing
        )
        return (frame * self._target_gain).astype(np.float32, copy=False)

    def _maybe_start_analysis(self) -> None:
        now = time.perf_counter()
        if self._analysis_running:
            return
        if now - self._last_analysis < self.settings.analysis_interval_seconds:
            return
        self._last_analysis = now

        with self._lock:
            required = int(self.sample_rate * self.settings.analysis_window_seconds)
            if self._audio_buffer.size < required:
                return
            audio = self._audio_buffer[-required:].copy()

        self._analysis_running = True
        thread = threading.Thread(
            target=self._analyze,
            args=(audio,),
            daemon=True,
            name="solomic-voiceprint-analysis",
        )
        thread.start()

    def _analyze(self, audio: np.ndarray) -> None:
        try:
            if not self._vad.has_speech(audio, self.sample_rate):
                similarity = 0.0
            else:
                embedding = self.embedder.embed_audio(audio, self.sample_rate)
                similarity = cosine_similarity(self.target_embedding, embedding)
            self._similarity = similarity
            if self.on_match is not None:
                self.on_match(similarity, self._target_gain)
        except Exception as exc:  # pragma: no cover - depends on optional model
            if self.on_status is not None:
                self.on_status(f"声纹匹配失败：{exc}")
        finally:
            self._analysis_running = False

    def _gain_from_similarity(self, similarity: float) -> float:
        low = self.settings.low_threshold
        high = self.settings.high_threshold
        if high <= low:
            high = low + 0.01
        if similarity <= low:
            return self.settings.non_target_gain
        if similarity >= high:
            return 1.0
        ratio = (similarity - low) / (high - low)
        return self.settings.non_target_gain + ratio * (1.0 - self.settings.non_target_gain)

    def _append_audio(self, mono: np.ndarray) -> None:
        mono = np.asarray(mono, dtype=np.float32)
        with self._lock:
            self._audio_buffer = np.concatenate([self._audio_buffer, mono])
            if self._audio_buffer.size > self._max_samples:
                self._audio_buffer = self._audio_buffer[-self._max_samples :]

    @staticmethod
    def _to_mono(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            return frame.reshape(-1, 1)
        if frame.shape[1] == 1:
            return frame
        return np.mean(frame, axis=1, keepdims=True).astype(np.float32, copy=False)

    @staticmethod
    def _rms(audio: np.ndarray) -> float:
        if audio.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio))))
