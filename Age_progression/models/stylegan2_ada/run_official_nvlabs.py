"""Helper to clone and launch the official NVlabs/stylegan2-ada-pytorch repository on a CUDA GPU."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_REPO_DIR = Path(__file__).resolve().parent / "nvlabs_repo"
NVLABS_URL = "https://github.com/NVlabs/stylegan2-ada-pytorch.git"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone/prepare/run official NVlabs StyleGAN2-ADA on UTKFace.")
    parser.add_argument("--source-dir", type=Path, default=PROJECT_ROOT / "data" / "stylegan2_utkface", help="Folder containing square PNGs + dataset.json from prepare_utkface.py.")
    parser.add_argument("--zip-path", type=Path, default=PROJECT_ROOT / "data" / "stylegan2_utkface.zip", help="Output zip path for NVlabs dataset_tool.py.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "stylegan2_ada_nvlabs")
    parser.add_argument("--repo-dir", type=Path, default=DEFAULT_REPO_DIR)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--kimg", type=int, default=2000)
    parser.add_argument("--cond", action="store_true", help="Train class-conditional StyleGAN2-ADA using UTKFace age-group labels.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    commands: list[tuple[list[str], Path | None]] = []
    if not args.repo_dir.exists():
        commands.append((["git", "clone", NVLABS_URL, str(args.repo_dir)], None))

    commands.append(
        (
            [
                sys.executable,
                str(args.repo_dir / "dataset_tool.py"),
                f"--source={args.source_dir}",
                f"--dest={args.zip_path}",
            ],
            args.repo_dir,
        )
    )

    train_cmd = [
        sys.executable,
        str(args.repo_dir / "train.py"),
        f"--outdir={args.out_dir}",
        f"--data={args.zip_path}",
        f"--gpus={args.gpus}",
        f"--kimg={args.kimg}",
        "--cfg=auto",
        "--mirror=1",
        f"--cond={'1' if args.cond else '0'}",
    ]
    commands.append((train_cmd, args.repo_dir))

    if args.dry_run:
        for cmd, cwd in commands:
            prefix = f"(cd {cwd}) " if cwd else ""
            print(prefix + " ".join(cmd))
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Official NVlabs/stylegan2-ada-pytorch requires a CUDA GPU (`torch.cuda.is_available() == False`). "
            "Run this script on a CUDA machine or pass `--dry-run` to inspect the commands."
        )

    for cmd, cwd in commands:
        run(cmd, cwd=cwd)


if __name__ == "__main__":
    main()
