"""Training utilities: seeding, device selection, dataloaders, checkpoints, sample grids."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from common.utkface_dataset import SyntheticFaceDataset, UTKFaceDataset


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_dataloader(
    data_path: Optional[str],
    image_size: int,
    batch_size: int,
    num_workers: int = 2,
    split: str = "train",
    smoke_test: bool = False,
    num_groups: int = 5,
    max_samples: Optional[int] = None,
) -> DataLoader:
    if smoke_test:
        dataset = SyntheticFaceDataset(
            num_samples=max(batch_size * 2, 16),
            image_size=image_size,
            num_groups=num_groups,
        )
        effective_workers = 0
    else:
        if not data_path:
            raise ValueError("`--data-path` is required unless `--smoke-test` is enabled.")
        dataset = UTKFaceDataset(
            manifest_or_dir=data_path,
            image_size=image_size,
            split=split,
            is_train=(split == "train"),
            max_samples=max_samples,
        )
        effective_workers = num_workers

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=effective_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=len(dataset) >= batch_size,
    )


def save_sample_grid(tensor_images: torch.Tensor, out_path: str | Path, nrow: int = 4) -> None:
    """Save a batch of [-1, 1] tensors as an RGB grid image."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = (tensor_images.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5
    save_image(imgs, str(path), nrow=nrow)


def save_checkpoint(state: Dict[str, object], out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))
