from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Placeholder entrypoint for the first small TSE training run."
    )
    parser.add_argument("--manifest", default="datasets/tse_mixtures/manifest.jsonl")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--chunk-seconds", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out-dir", default="checkpoints/tse_small")
    args = parser.parse_args()

    print("TSE training scaffold is ready.")
    print("Next implementation step: add Conv-TasNet/SpEx-style model and SI-SNR loss.")
    print(f"manifest={args.manifest}")
    print(f"sample_rate={args.sample_rate}")
    print(f"chunk_seconds={args.chunk_seconds}")
    print(f"batch_size={args.batch_size}")
    print(f"epochs={args.epochs}")
    print(f"out_dir={args.out_dir}")


if __name__ == "__main__":
    main()
