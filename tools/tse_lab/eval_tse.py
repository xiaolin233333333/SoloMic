from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a predicted TSE output.")
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--predicted", required=True)
    args = parser.parse_args()

    mixture, _ = _read(args.mixture)
    target, _ = _read(args.target)
    predicted, _ = _read(args.predicted)
    size = min(mixture.size, target.size, predicted.size)
    mixture = mixture[:size]
    target = target[:size]
    predicted = predicted[:size]

    print(f"mixture_vs_target_sisnr={_si_snr(mixture, target):.2f} dB")
    print(f"predicted_vs_target_sisnr={_si_snr(predicted, target):.2f} dB")


def _read(path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(Path(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    return audio.astype(np.float32, copy=False), int(sr)


def _si_snr(estimate: np.ndarray, target: np.ndarray) -> float:
    estimate = estimate - np.mean(estimate)
    target = target - np.mean(target)
    target_energy = np.sum(target * target) + 1e-8
    projection = np.sum(estimate * target) * target / target_energy
    noise = estimate - projection
    ratio = (np.sum(projection * projection) + 1e-8) / (np.sum(noise * noise) + 1e-8)
    return float(10.0 * np.log10(ratio))


if __name__ == "__main__":
    main()
