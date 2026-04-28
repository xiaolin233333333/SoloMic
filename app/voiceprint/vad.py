from __future__ import annotations

import numpy as np


class VoiceActivityDetector:
    def __init__(self) -> None:
        self._model = None

    def has_speech(self, audio: np.ndarray, sample_rate: int) -> bool:
        if audio.size == 0 or self._rms(audio) < 0.003:
            return False

        try:
            import torch
            import torchaudio.functional as F
            from silero_vad import get_speech_timestamps, load_silero_vad
        except Exception:
            return self._rms(audio) >= 0.004

        waveform = torch.as_tensor(audio, dtype=torch.float32)
        if sample_rate != 16000:
            waveform = F.resample(waveform, sample_rate, 16000)
        if self._model is None:
            self._model = load_silero_vad(onnx=False)
        speech = get_speech_timestamps(
            waveform,
            self._model,
            sampling_rate=16000,
            min_speech_duration_ms=180,
            min_silence_duration_ms=80,
        )
        return len(speech) > 0

    @staticmethod
    def _rms(audio: np.ndarray) -> float:
        if audio.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio))))
