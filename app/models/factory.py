from __future__ import annotations

from pathlib import Path

from app.models.base_model import BaseDenoiseModel, PassthroughModel
from app.models.deepfilternet_cli import DeepFilterNetCliModel
from app.models.deepfilternet_quality import DeepFilterNetQualityModel
from app.models.deepfilternet_realtime import DeepFilterNetRealtimeModel
from app.models.realtime_denoise import RealtimeSpectralDenoiseModel


def create_model(
    *,
    model_name: str,
    project_root: Path,
    strength: int = 75,
    sample_rate: int = 48000,
) -> BaseDenoiseModel:
    if model_name == "deepfilternet_cli":
        return DeepFilterNetCliModel(project_root=project_root)
    if model_name == "deepfilternet_quality":
        return DeepFilterNetQualityModel(strength=strength, sample_rate=sample_rate)
    if model_name == "deepfilternet_realtime":
        return DeepFilterNetRealtimeModel(strength=strength, sample_rate=sample_rate)
    if model_name == "realtime_basic":
        return RealtimeSpectralDenoiseModel(strength=strength)
    return PassthroughModel()
