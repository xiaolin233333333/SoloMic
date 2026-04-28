from __future__ import annotations

from pathlib import Path

import numpy as np


class SpeakerEmbedder:
    def __init__(self, *, project_root: Path, device: str | None = None) -> None:
        self.project_root = project_root
        self.device = device or self._default_device()
        self._classifier = None

    def embed_file(self, audio_path: Path) -> np.ndarray:
        classifier = self._ensure_classifier()
        signal = classifier.load_audio(str(audio_path))
        embedding = classifier.encode_batch(signal).squeeze().detach().cpu().numpy()
        return self._normalize(embedding.astype(np.float32, copy=False))

    def embed_audio(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        classifier = self._ensure_classifier()
        import torch
        import torchaudio.functional as F

        waveform = torch.as_tensor(audio, dtype=torch.float32)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.T[:1]
        if sample_rate != 16000:
            waveform = F.resample(waveform, sample_rate, 16000)
        embedding = classifier.encode_batch(waveform).squeeze().detach().cpu().numpy()
        return self._normalize(embedding.astype(np.float32, copy=False))

    def _ensure_classifier(self):  # noqa: ANN202
        if self._classifier is not None:
            return self._classifier

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except Exception:
            try:
                from speechbrain.pretrained import EncoderClassifier
            except Exception as exc:  # pragma: no cover - depends on optional install
                raise RuntimeError(
                    "缺少 SpeechBrain。请先运行 install_ai_deps.cmd 安装声纹依赖。"
                ) from exc

        savedir = self.project_root / ".cache" / "speechbrain" / "spkrec-ecapa-voxceleb"
        run_opts = {"device": self.device}
        self._classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(savedir),
            run_opts=run_opts,
        )
        return self._classifier

    @staticmethod
    def _default_device() -> str:
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray:
        flat = embedding.reshape(-1).astype(np.float32, copy=False)
        norm = float(np.linalg.norm(flat))
        if norm <= 1e-8:
            return flat
        return flat / norm


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float32).reshape(-1)
    right = np.asarray(right, dtype=np.float32).reshape(-1)
    if left.size != right.size or left.size == 0:
        return 0.0
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(left, right) / denom)
