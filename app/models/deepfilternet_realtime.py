from __future__ import annotations

from collections import deque

import numpy as np

from app.models.base_model import BaseDenoiseModel


class DeepFilterNetRealtimeModel(BaseDenoiseModel):
    name = "deepfilternet_realtime"
    supports_streaming = True
    supports_file_processing = False

    def __init__(self, *, strength: int = 100, sample_rate: int = 48000) -> None:
        self.strength = max(0, min(100, strength))
        self.sample_rate = sample_rate
        self._loaded = False
        self._model = None
        self._df_state = None
        self._nb_df = None
        self._device = None
        self._history: deque[float] = deque(maxlen=480)
        self._window_size = 960

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        assert self._model is not None
        assert self._df_state is not None
        assert self._nb_df is not None
        assert self._device is not None

        import torch
        from df.enhance import df_features
        from df.utils import as_complex

        mono = self._to_mono(frame)
        frame_len = mono.shape[0]
        current = mono[:, 0].astype(np.float32, copy=False)

        history = np.asarray(self._history, dtype=np.float32)
        if history.size == 0:
            history = np.zeros(max(0, self._window_size - frame_len), dtype=np.float32)

        window = np.concatenate([history, current])
        if window.size < self._window_size:
            pad = np.zeros(self._window_size - window.size, dtype=np.float32)
            window = np.concatenate([pad, window])
        elif window.size > self._window_size:
            window = window[-self._window_size :]

        audio = torch.as_tensor(window.reshape(1, -1), dtype=torch.float32)
        spec, erb_feat, spec_feat = df_features(
            audio,
            self._df_state,
            self._nb_df,
            device=self._device,
        )

        with torch.no_grad():
            enhanced = self._model(spec.clone(), erb_feat, spec_feat)[0].cpu()

        enhanced = as_complex(enhanced.squeeze(1))
        output = self._df_state.synthesis(enhanced.numpy())
        output_frame = output[0, -frame_len:].astype(np.float32, copy=False)

        wet = self.strength / 100.0
        mixed = current * (1.0 - wet) + output_frame * wet
        mixed = self._restore_clarity(
            original=current,
            enhanced=mixed,
            sample_rate=self.sample_rate,
        )
        mixed = np.clip(mixed, -1.0, 1.0).astype(np.float32, copy=False)

        self._history.extend(current.tolist())
        return mixed.reshape(-1, 1)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        import torch
        from df.enhance import init_df
        from df.model import ModelParams
        from df.modules import get_device

        model, df_state, _suffix = init_df(log_file=None, log_level="ERROR")
        model.eval()
        self._model = model
        self._df_state = df_state
        self._nb_df = getattr(model, "nb_df", getattr(model, "df_bins", ModelParams().nb_df))
        self._device = get_device()
        self._window_size = int(df_state.fft_size())
        self._history = deque(maxlen=max(0, self._window_size - int(df_state.hop_size())))
        self._loaded = True

        # Warm up PyTorch kernels outside of the audio callback path.
        warm = np.zeros((int(df_state.hop_size()), 1), dtype=np.float32)
        self.process_frame(warm)

    @staticmethod
    def _to_mono(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            return frame.reshape(-1, 1)
        if frame.shape[1] == 1:
            return frame
        mono = np.mean(frame, axis=1, keepdims=True)
        return mono.astype(np.float32, copy=False)

    @staticmethod
    def _restore_clarity(
        *,
        original: np.ndarray,
        enhanced: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        if original.size < 16 or enhanced.size != original.size:
            return enhanced

        spectrum = np.fft.rfft(enhanced)
        original_spectrum = np.fft.rfft(original)
        freqs = np.fft.rfftfreq(enhanced.size, d=1.0 / sample_rate)

        presence = (freqs >= 1800.0) & (freqs <= 5200.0)
        air = (freqs > 5200.0) & (freqs <= 9500.0)

        shaped = spectrum.copy()
        shaped[presence] *= 1.12
        shaped[air] = shaped[air] * 1.04 + original_spectrum[air] * 0.08

        restored = np.fft.irfft(shaped, n=enhanced.size)
        return restored.astype(np.float32, copy=False)
