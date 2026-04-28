from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from app.voiceprint.embedder import SpeakerEmbedder


@dataclass(slots=True)
class VoiceProfile:
    name: str
    sample_rate: int
    duration_seconds: float
    created_at: str
    reference_file: str
    embedding_file: str
    backend: str = "speechbrain-ecapa-voxceleb"


class VoiceProfileManager:
    def __init__(self, *, project_root: Path) -> None:
        self.project_root = project_root
        self.profile_root = project_root / "voice_profiles"

    def default_profile_dir(self) -> Path:
        return self.profile_root / "default"

    def has_default_profile(self) -> bool:
        return (self.default_profile_dir() / "profile.json").exists()

    def save_default_profile(
        self,
        *,
        audio: np.ndarray,
        sample_rate: int,
        embedder: SpeakerEmbedder,
    ) -> VoiceProfile:
        profile_dir = self.default_profile_dir()
        profile_dir.mkdir(parents=True, exist_ok=True)

        reference_file = profile_dir / "reference.wav"
        embedding_file = profile_dir / "embedding.npy"
        profile_file = profile_dir / "profile.json"

        mono = self._to_mono(audio)
        sf.write(reference_file, mono, sample_rate)
        embedding = embedder.embed_audio(mono, sample_rate)
        np.save(embedding_file, embedding)

        profile = VoiceProfile(
            name="default",
            sample_rate=sample_rate,
            duration_seconds=float(mono.size / sample_rate),
            created_at=datetime.now().isoformat(timespec="seconds"),
            reference_file=str(reference_file.relative_to(profile_dir)),
            embedding_file=str(embedding_file.relative_to(profile_dir)),
        )
        profile_file.write_text(
            json.dumps(asdict(profile), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return profile

    def load_default_embedding(self) -> np.ndarray:
        profile_dir = self.default_profile_dir()
        profile_file = profile_dir / "profile.json"
        if not profile_file.exists():
            raise RuntimeError("还没有录入声纹，请先点击“录入我的声纹”。")

        data = json.loads(profile_file.read_text(encoding="utf-8"))
        embedding_path = profile_dir / data["embedding_file"]
        if not embedding_path.exists():
            raise RuntimeError(f"声纹 embedding 文件不存在：{embedding_path}")
        return np.load(embedding_path).astype(np.float32, copy=False)

    def load_default_profile(self) -> VoiceProfile:
        profile_file = self.default_profile_dir() / "profile.json"
        if not profile_file.exists():
            raise RuntimeError("还没有录入声纹，请先点击“录入我的声纹”。")
        return VoiceProfile(**json.loads(profile_file.read_text(encoding="utf-8")))

    @staticmethod
    def _to_mono(audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 1:
            return audio
        return np.mean(audio, axis=1).astype(np.float32, copy=False)
