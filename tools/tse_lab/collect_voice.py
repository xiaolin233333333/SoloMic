from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import sounddevice as sd
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect clean target speaker audio.")
    parser.add_argument("--out-dir", default="datasets/target_voice")
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"target_{datetime.now():%Y%m%d_%H%M%S}.wav"

    print(f"Recording {args.seconds}s at {args.sample_rate} Hz...")
    audio = sd.rec(
        int(args.seconds * args.sample_rate),
        samplerate=args.sample_rate,
        channels=1,
        dtype="float32",
        device=args.device,
    )
    sd.wait()
    sf.write(out_file, audio, args.sample_rate)
    print(f"Saved: {out_file}")


if __name__ == "__main__":
    main()
