from __future__ import annotations

import numpy as np

from app.models.base_model import BaseDenoiseModel


class RealtimeSpectralDenoiseModel(BaseDenoiseModel):
    name = "realtime_basic"
    supports_streaming = True
    supports_file_processing = False

    def __init__(self, *, strength: int = 75) -> None:
        self.strength = max(0, min(100, strength))
        self._noise_psd: np.ndarray | None = None
        self._prev_gain: np.ndarray | None = None
        self._noise_rms = 0.0

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.size == 0:
            return frame

        mono = self._to_mono(frame)
        signal = mono[:, 0].astype(np.float32, copy=False)
        n = signal.shape[0]

        spectrum = np.fft.rfft(signal)
        magnitude = np.abs(spectrum)
        power = magnitude * magnitude
        rms = self._rms(signal)

        if self._noise_psd is None:
            self._noise_psd = power.copy()
            self._prev_gain = np.ones_like(power, dtype=np.float32)
            self._noise_rms = rms

        assert self._noise_psd is not None
        assert self._prev_gain is not None

        # Update noise estimate more aggressively when the frame looks quiet.
        speech_threshold = max(self._noise_rms * 1.8, 0.015)
        if rms < speech_threshold:
            self._noise_psd = 0.92 * self._noise_psd + 0.08 * power
            self._noise_rms = 0.97 * self._noise_rms + 0.03 * rms
        else:
            self._noise_psd = 0.995 * self._noise_psd + 0.005 * power
            self._noise_rms = 0.995 * self._noise_rms + 0.005 * min(rms, self._noise_rms + 0.01)

        snr = power / (self._noise_psd + 1e-8)
        base_gain = snr / (snr + 1.0)

        strength_ratio = self.strength / 100.0
        min_gain = 0.08 + (1.0 - strength_ratio) * 0.35
        shaped_gain = np.power(base_gain, 0.55 + strength_ratio * 1.25)
        target_gain = np.clip(shaped_gain, min_gain, 1.0)

        # Smooth gain between frames to reduce musical noise and popping.
        smoothed_gain = 0.82 * self._prev_gain + 0.18 * target_gain
        self._prev_gain = smoothed_gain.astype(np.float32, copy=False)

        enhanced_spectrum = spectrum * self._prev_gain
        enhanced = np.fft.irfft(enhanced_spectrum, n=n).astype(np.float32, copy=False)
        enhanced = np.clip(enhanced, -1.0, 1.0)
        return enhanced.reshape(-1, 1)

    @staticmethod
    def _to_mono(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            return frame.reshape(-1, 1)
        if frame.shape[1] == 1:
            return frame
        mono = np.mean(frame, axis=1, keepdims=True)
        return mono.astype(np.float32, copy=False)

    @staticmethod
    def _rms(signal: np.ndarray) -> float:
        if signal.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(signal))))
