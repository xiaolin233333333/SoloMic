from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(slots=True)
class InputConfig:
    source_type: str = "microphone"
    input_device_index: int | None = None
    audio_file: str = ""
    loop_audio_file: bool = False
    sample_rate: int = 48000
    block_size: int = 480
    channels: int = 1


@dataclass(slots=True)
class OutputConfig:
    output_device_index: int | None = None
    enable_monitor: bool = True


@dataclass(slots=True)
class ModelConfig:
    model_name: str = "none"
    model_path: str = ""
    device: str = "cpu"
    strength: int = 75


@dataclass(slots=True)
class VoiceIsolationConfig:
    enabled: bool = False
    high_threshold: int = 65
    low_threshold: int = 45
    non_target_gain: int = 18
    smoothing: int = 16


@dataclass(slots=True)
class AppConfig:
    input: InputConfig
    output: OutputConfig
    model: ModelConfig
    voice_isolation: VoiceIsolationConfig

    @classmethod
    def default(cls) -> "AppConfig":
        return cls(
            input=InputConfig(),
            output=OutputConfig(),
            model=ModelConfig(),
            voice_isolation=VoiceIsolationConfig(),
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, indent=2)

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        if not path.exists():
            return cls.default()

        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            input=InputConfig(**data.get("input", {})),
            output=OutputConfig(**data.get("output", {})),
            model=ModelConfig(**data.get("model", {})),
            voice_isolation=VoiceIsolationConfig(**data.get("voice_isolation", {})),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
