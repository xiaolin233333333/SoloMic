from __future__ import annotations

from collections import deque

import numpy as np

from app.models.base_model import BaseDenoiseModel


class DeepFilterNetQualityModel(BaseDenoiseModel):
    name = "deepfilternet_quality"
    supports_streaming = True
    supports_file_processing = False

    def __init__(
        self,
        *,
        strength: int = 75,
        sample_rate: int = 48000,
        segment_ms: int = 100,
        context_ms: int = 100,
    ) -> None:
        self.strength = max(0, min(100, strength))
        self.sample_rate = sample_rate
        self.segment_samples = max(480, int(sample_rate * segment_ms / 1000))
        self.context_samples = max(480, int(sample_rate * context_ms / 1000))
        self.window_samples = self.context_samples * 2 + self.segment_samples

        self._loaded = False
        self._model = None
        self._df_state = None
        self._input_buffer = np.zeros(self.context_samples, dtype=np.float32)
        self._output_queue: deque[float] = deque()

    def estimated_algorithmic_latency_ms(self) -> float:
        return 1000.0 * (self.segment_samples + self.context_samples) / self.sample_rate

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        if self.strength <= 0:
            return self._to_mono(frame)

        self._ensure_loaded()
        mono = self._to_mono(frame)
        frame_len = mono.shape[0]
        current = mono[:, 0].astype(np.float32, copy=False)

        self._input_buffer = np.concatenate([self._input_buffer, current])
        while self._input_buffer.size >= self.window_samples:
            window = self._input_buffer[: self.window_samples]
            segment = self._process_window(window)
            self._output_queue.extend(segment.tolist())
            self._input_buffer = self._input_buffer[self.segment_samples :]

        output = np.zeros(frame_len, dtype=np.float32)
        for index in range(frame_len):
            if not self._output_queue:
                break
            output[index] = self._output_queue.popleft()

        return output.reshape(-1, 1)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.sample_rate != 48000:
            raise RuntimeError("DeepFilterNet 质量优先模式当前需要 48000 Hz 采样率。")

        import torch
        from df.enhance import enhance, init_df

        model, df_state, _suffix = init_df(log_file=None, log_level="ERROR")
        model.eval()
        self._model = model
        self._df_state = df_state
        self._loaded = True

        # Warm up the official enhancement path before live audio reaches it.
        silence = torch.zeros((1, self.window_samples), dtype=torch.float32)
        enhance(model, df_state, silence, pad=True, atten_lim_db=self._atten_lim_db())

    def _process_window(self, window: np.ndarray) -> np.ndarray:
        assert self._model is not None
        assert self._df_state is not None

        import torch
        from df.enhance import enhance

        audio = torch.as_tensor(window.reshape(1, -1), dtype=torch.float32)
        enhanced = enhance(
            self._model,
            self._df_state,
            audio,
            pad=True,
            atten_lim_db=self._atten_lim_db(),
        )
        enhanced_np = enhanced[0].cpu().numpy().astype(np.float32, copy=False)

        start = self.context_samples
        end = start + self.segment_samples
        original_segment = window[start:end]
        enhanced_segment = enhanced_np[start:end]

        wet = 0.25 + 0.75 * (self.strength / 100.0)
        mixed = original_segment * (1.0 - wet) + enhanced_segment * wet
        mixed = self._restore_presence(original_segment, mixed)
        mixed = self._match_loudness(original_segment, mixed)
        return np.clip(mixed, -1.0, 1.0).astype(np.float32, copy=False)

    def _atten_lim_db(self) -> float:
        if self.strength <= 0:
            return 0.0
        return 6.0 + 0.26 * self.strength

    def _restore_presence(self, original: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
        if original.size < 32 or original.size != enhanced.size:
            return enhanced

        spectrum = np.fft.rfft(enhanced)
        original_spectrum = np.fft.rfft(original)
        freqs = np.fft.rfftfreq(enhanced.size, d=1.0 / self.sample_rate)

        speech_presence = (freqs >= 1600.0) & (freqs <= 4800.0)
        air = (freqs > 4800.0) & (freqs <= 9000.0)

        shaped = spectrum.copy()
        shaped[speech_presence] *= 1.06
        shaped[air] = shaped[air] * 1.02 + original_spectrum[air] * 0.04
        return np.fft.irfft(shaped, n=enhanced.size).astype(np.float32, copy=False)

    @staticmethod
    def _match_loudness(original: np.ndarray, enhanced: np.ndarray) -> np.ndarray:
        original_rms = float(np.sqrt(np.mean(np.square(original))) + 1e-8)
        enhanced_rms = float(np.sqrt(np.mean(np.square(enhanced))) + 1e-8)
        if original_rms < 0.003 or enhanced_rms < 1e-6:
            return enhanced

        gain = np.clip(original_rms / enhanced_rms, 0.65, 1.9)
        return enhanced * gain

    @staticmethod
    def _to_mono(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            return frame.reshape(-1, 1)
        if frame.shape[1] == 1:
            return frame
        mono = np.mean(frame, axis=1, keepdims=True)
        return mono.astype(np.float32, copy=False)
