"""Prepare UTKFace images for Re-Aging GAN, IPCGAN, and StyleGAN2-ADA.

Tasks performed:
1. Optionally download UTKFace Aligned&Cropped from Hugging Face (`py97/UTKFace-Cropped`) via `git-xet` / `git clone` (when `--download` is passed).
2. Extract downloaded `.tar.gz` / `.zip` archives if image files are not extracted yet.
3. Scan source folder for valid `[age]_[gender]_[race]_[date&time].jpg` images.
4. Verify images can be opened cleanly with Pillow, split into train/val, and write `data/processed/metadata.csv`.
5. Optionally export a clean resized StyleGAN2-ADA image folder + `dataset.json` (`--export-stylegan-dir`).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.utkface_dataset import (
    DEFAULT_AGE_BINS,
    UTKFaceRecord,
    save_stylegan_dataset_json,
    scan_utkface_directory,
)

# Hugging Face dataset repository mirroring UTKFace Aligned&Cropped faces
HF_UTKFACE_SSH_URL = "git@hf.co:datasets/py97/UTKFace-Cropped"
HF_UTKFACE_HTTPS_URL = "https://huggingface.co/datasets/py97/UTKFace-Cropped"


def is_git_xet_installed() -> bool:
    """Return True if `git-xet` is installed on PATH or configured in git."""
    if shutil.which("git-xet") is not None:
        return True
    proc = subprocess.run(
        ["git", "config", "--get", "lfs.customtransfer.xet.path"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def ensure_git_xet(install_if_missing: bool = True) -> None:
    """Ensure `git-xet` is available, installing via `winget install git-xet` on Windows if needed."""
    if is_git_xet_installed():
        return
    if install_if_missing and sys.platform == "win32" and shutil.which("winget") is not None:
        print("Installing git-xet via winget ...")
        subprocess.run(
            [
                "winget",
                "install",
                "git-xet",
                "--accept-source-agreements",
                "--accept-package-agreements",
            ],
            check=True,
        )
        return
    raise RuntimeError(
        "git-xet is not installed. On Windows, run `winget install git-xet` "
        "and ensure `git` is available."
    )


def extract_archives(raw_dir: Path) -> bool:
    """Extract any `.zip`, `.tar.gz`, or `.tgz` archives inside `raw_dir`."""
    if not raw_dir.exists():
        return False

    extracted = False
    for archive in sorted(raw_dir.rglob("*.zip")):
        print(f"Extracting {archive} ...")
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(raw_dir)
        extracted = True
    for pattern in ("*.tar.gz", "*.tgz"):
        for tar_path in sorted(raw_dir.rglob(pattern)):
            print(f"Extracting {tar_path} ...")
            shutil.unpack_archive(str(tar_path), str(raw_dir))
            extracted = True
    return extracted


def try_download_utkface(
    raw_dir: Path,
    repo_url: str = HF_UTKFACE_SSH_URL,
    skip_smudge: bool = False,
    install_git_xet: bool = True,
) -> None:
    """Clone `py97/UTKFace-Cropped` using git-xet and extract archives."""
    if shutil.which("git") is None:
        raise RuntimeError("`git` is not installed or not on PATH.")

    ensure_git_xet(install_if_missing=install_git_xet)

    env = os.environ.copy()
    if skip_smudge:
        env["GIT_LFS_SKIP_SMUDGE"] = "1"

    if (raw_dir / ".git").exists():
        print(f"Repository already exists in {raw_dir}.")
        if not skip_smudge:
            print("Pulling large files via git lfs/xet ...")
            subprocess.run(["git", "-C", str(raw_dir), "lfs", "pull"], env=env, check=True)
    else:
        if raw_dir.exists() and any(raw_dir.iterdir()):
            raise RuntimeError(
                f"Target directory `{raw_dir}` already exists and is not empty. "
                "Remove it or pass a different `--raw-dir`."
            )
        if raw_dir.exists():
            raw_dir.rmdir()
        raw_dir.parent.mkdir(parents=True, exist_ok=True)

        print(f"Cloning {repo_url} into {raw_dir} ...")
        try:
            subprocess.run(["git", "clone", repo_url, str(raw_dir)], env=env, check=True)
        except subprocess.CalledProcessError:
            if repo_url != HF_UTKFACE_SSH_URL:
                raise
            print(
                f"SSH clone from `{HF_UTKFACE_SSH_URL}` failed; "
                f"falling back to HTTPS `{HF_UTKFACE_HTTPS_URL}` ..."
            )
            if raw_dir.exists() and not (raw_dir / ".git").exists():
                shutil.rmtree(raw_dir, ignore_errors=True)
            subprocess.run(["git", "clone", HF_UTKFACE_HTTPS_URL, str(raw_dir)], env=env, check=True)

    if skip_smudge:
        print(
            f"Cloned pointer files only (`GIT_LFS_SKIP_SMUDGE=1`) into {raw_dir}. "
            "Run without `--skip-smudge` (or run `git lfs pull`) to fetch the image archive."
        )
        return

    extract_archives(raw_dir)


def verify_records(records: list[UTKFaceRecord]) -> list[UTKFaceRecord]:
    """Keep only readable RGB images."""
    valid: list[UTKFaceRecord] = []
    for rec in tqdm(records, desc="Verifying images", unit="img"):
        try:
            with Image.open(rec.path) as img:
                img.verify()
            valid.append(rec)
        except Exception:
            continue
    return valid


def write_manifest(records: list[UTKFaceRecord], out_csv: Path, val_ratio: float, seed: int) -> list[UTKFaceRecord]:
    """Assign train/val splits and write `metadata.csv`."""
    rng = random.Random(seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)
    val_count = max(1, int(len(records) * val_ratio)) if len(records) > 10 else 0
    val_set = set(indices[:val_count])

    split_records: list[UTKFaceRecord] = []
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["path", "age", "gender", "race", "age_group", "age_bin", "split"],
        )
        writer.writeheader()
        for idx, rec in enumerate(records):
            split = "val" if idx in val_set else "train"
            updated = UTKFaceRecord(
                path=rec.path,
                age=rec.age,
                gender=rec.gender,
                race=rec.race,
                age_group=rec.age_group,
                split=split,
            )
            split_records.append(updated)
            writer.writerow(
                {
                    "path": updated.path,
                    "age": updated.age,
                    "gender": updated.gender,
                    "race": updated.race,
                    "age_group": updated.age_group,
                    "age_bin": DEFAULT_AGE_BINS[updated.age_group][2],
                    "split": updated.split,
                }
            )
    return split_records


def export_stylegan_folder(
    records: list[UTKFaceRecord],
    out_dir: Path,
    image_size: int = 128,
) -> None:
    """Create square resized RGB images + `dataset.json` for StyleGAN2-ADA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: list[UTKFaceRecord] = []
    for idx, rec in enumerate(tqdm(records, desc=f"Exporting StyleGAN2-ADA ({image_size}x{image_size})")):
        target_name = f"{idx:06d}_{Path(rec.path).stem}.png"
        target_path = out_dir / target_name
        with Image.open(rec.path) as img:
            img = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
            img.save(target_path)
        exported.append(
            UTKFaceRecord(
                path=str(target_path),
                age=rec.age,
                gender=rec.gender,
                race=rec.race,
                age_group=rec.age_group,
                split=rec.split,
            )
        )
    save_stylegan_dataset_json(exported, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare UTKFace dataset for all 3 age-progression models.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "utkface_raw", help="Directory containing UTKFace images.")
    parser.add_argument("--out-csv", type=Path, default=PROJECT_ROOT / "data" / "processed" / "metadata.csv", help="Output manifest CSV path.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-verify", action="store_true", help="Skip opening every image with Pillow.")
    parser.add_argument("--download", action="store_true", help="Clone py97/UTKFace-Cropped from Hugging Face using git-xet and extract archives.")
    parser.add_argument("--skip-smudge", action="store_true", help="With --download, clone with GIT_LFS_SKIP_SMUDGE=1 (pointer files only).")
    parser.add_argument("--repo-url", type=str, default=HF_UTKFACE_SSH_URL, help="Git repository URL for UTKFace-Cropped.")
    parser.add_argument("--no-install-git-xet", action="store_true", help="Do not run `winget install git-xet` automatically if git-xet is missing.")
    parser.add_argument("--export-stylegan-dir", type=Path, default=None, help="Optional folder to write square PNGs + dataset.json for StyleGAN2-ADA.")
    parser.add_argument("--stylegan-size", type=int, default=128, help="Target resolution when exporting StyleGAN2-ADA dataset.")
    args = parser.parse_args()

    if args.download:
        try_download_utkface(
            args.raw_dir,
            repo_url=args.repo_url,
            skip_smudge=args.skip_smudge,
            install_git_xet=not args.no_install_git_xet,
        )
        if args.skip_smudge:
            return

    records = scan_utkface_directory(args.raw_dir)
    if not records and extract_archives(args.raw_dir):
        records = scan_utkface_directory(args.raw_dir)

    if not records:
        print(f"[ERROR] No valid UTKFace images (`[age]_[gender]_[race]_*.jpg`) found in: {args.raw_dir}")
        print(f"Place extracted UTKFace images into `{args.raw_dir}` or pass `--download` / `--raw-dir <path>`.")
        print(f"Dataset repo: {HF_UTKFACE_SSH_URL} (HTTPS: {HF_UTKFACE_HTTPS_URL})")
        sys.exit(1)

    if not args.skip_verify:
        records = verify_records(records)

    split_records = write_manifest(records, args.out_csv, val_ratio=args.val_ratio, seed=args.seed)

    group_counts = Counter(r.age_group for r in split_records)
    print(f"Prepared {len(split_records)} images -> {args.out_csv}")
    for idx, (_, _, label) in enumerate(DEFAULT_AGE_BINS):
        print(f"  Group {idx} ({label}): {group_counts.get(idx, 0)}")

    if args.export_stylegan_dir is not None:
        train_only = [r for r in split_records if r.split == "train"]
        export_stylegan_folder(train_only, args.export_stylegan_dir, image_size=args.stylegan_size)
        print(f"Exported StyleGAN2-ADA dataset -> {args.export_stylegan_dir}")


if __name__ == "__main__":
    main()
