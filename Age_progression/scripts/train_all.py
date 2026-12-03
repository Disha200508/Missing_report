"""Convenience runner to train Re-Aging GAN (RAGAN), IPCGAN, and StyleGAN2-ADA sequentially."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_SCRIPTS = {
    "ragan": PROJECT_ROOT / "models" / "ragan" / "train.py",
    "ipcgan": PROJECT_ROOT / "models" / "ipcgan" / "train.py",
    "stylegan2_ada": PROJECT_ROOT / "models" / "stylegan2_ada" / "train.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RAGAN, IPCGAN, and StyleGAN2-ADA on UTKFace.")
    parser.add_argument("--models", nargs="+", default=["ragan", "ipcgan", "stylegan2_ada"], choices=list(MODEL_SCRIPTS.keys()))
    parser.add_argument("--data-path", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "metadata.csv"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic smoke tests across all selected models.")
    args = parser.parse_args()

    for name in args.models:
        script = MODEL_SCRIPTS[name]
        cmd = [
            sys.executable,
            str(script),
            "--data-path",
            args.data_path,
            "--image-size",
            str(args.image_size),
            "--batch-size",
            str(args.batch_size),
            "--epochs",
            str(args.epochs),
            "--device",
            args.device,
        ]
        if args.smoke_test:
            cmd.append("--smoke-test")
        print(f"\n=== Running {name} ===")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
