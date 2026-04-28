from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description="Create synthetic TSE mixtures.")
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--other-dir", required=True)
    parser.add_argument("--noise-dir", default="")
    parser.add_argument("--out-dir", default="datasets/tse_mixtures")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    target_files = _audio_files(Path(args.target_dir))
    other_files = _audio_files(Path(args.other_dir))
    noise_files = _audio_files(Path(args.noise_dir)) if args.noise_dir else []
    if not target_files:
        raise RuntimeError("target-dir has no audio files.")
    if not other_files:
        raise RuntimeError("other-dir has no audio files.")

    out_dir = Path(args.out_dir)
    for sub in ("mixture", "target", "reference"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    manifest = []
    samples = int(args.sample_rate * args.seconds)
    for index in range(args.count):
        target_file = random.choice(target_files)
        reference_file = random.choice(target_files)
        other_file = random.choice(other_files)
        noise_file = random.choice(noise_files) if noise_files else None

        target = _load_random_crop(target_file, samples)
        reference = _load_random_crop(reference_file, samples)
        other = _load_random_crop(other_file, samples)
        noise = _load_random_crop(noise_file, samples) if noise_file is not None else 0

        other_gain = random.uniform(0.25, 0.9)
        noise_gain = random.uniform(0.0, 0.35)
        mixture = target + other * other_gain + noise * noise_gain
        mixture = _peak_normalize(mixture)
        target = _peak_normalize(target)
        reference = _peak_normalize(reference)

        stem = f"sample_{index:06d}"
        mixture_path = out_dir / "mixture" / f"{stem}.wav"
        target_path = out_dir / "target" / f"{stem}.wav"
        reference_path = out_dir / "reference" / f"{stem}.wav"
        sf.write(mixture_path, mixture, args.sample_rate)
        sf.write(target_path, target, args.sample_rate)
        sf.write(reference_path, reference, args.sample_rate)
        manifest.append(
            {
                "mixture": str(mixture_path),
                "target": str(target_path),
                "reference": str(reference_path),
                "target_source": str(target_file),
                "other_source": str(other_file),
                "noise_source": str(noise_file) if noise_file else "",
            }
        )

    (out_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in manifest),
        encoding="utf-8",
    )
    print(f"Created {len(manifest)} samples in {out_dir}")


def _audio_files(root: Path) -> list[Path]:
    if not root or not root.exists():
        return []
    return [
        path
        for path in root.rglob("*")
        if path.suffix.lower() in {".wav", ".flac", ".ogg"}
    ]


def _load_random_crop(path: Path, samples: int) -> np.ndarray:
    audio, _sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size < samples:
        repeats = int(np.ceil(samples / max(1, audio.size)))
        audio = np.tile(audio, repeats)
    start = random.randint(0, max(0, audio.size - samples))
    return audio[start : start + samples].astype(np.float32, copy=False)


def _peak_normalize(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio)) + 1e-8)
    if peak <= 1.0:
        return audio.astype(np.float32, copy=False)
    return (audio / peak * 0.98).astype(np.float32, copy=False)


if __name__ == "__main__":
    main()
