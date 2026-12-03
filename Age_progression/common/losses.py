"""Shared loss modules for Re-Aging GAN, IPCGAN, and StyleGAN2-ADA."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PerceptualIdentityLoss(nn.Module):
    """Perceptual feature distance (VGG16/VGG19) for identity preservation."""

    def __init__(
        self,
        layer_indices: Sequence[int] = (3, 8, 17, 26),
        use_pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if use_pretrained else None
        vgg = models.vgg19(weights=weights).features.eval()
        for param in vgg.parameters():
            param.requires_grad = False

        max_idx = max(layer_indices) + 1
        self.slices = nn.ModuleList()
        prev = 0
        for idx in sorted(layer_indices):
            self.slices.append(nn.Sequential(*list(vgg.children())[prev : idx + 1]))
            prev = idx + 1
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        if max_idx == 0:
            raise ValueError("layer_indices cannot be empty")

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        # Convert [-1, 1] -> ImageNet normalized [0, 1]
        x01 = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
        if x01.shape[-1] < 64 or x01.shape[-2] < 64:
            x01 = F.interpolate(x01, size=(64, 64), mode="bilinear", align_corners=False)
        return (x01 - self.mean) / self.std

    def forward(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        g_feat = self._preprocess(generated)
        t_feat = self._preprocess(target)
        loss = torch.tensor(0.0, device=generated.device)
        for block in self.slices:
            g_feat = block(g_feat)
            with torch.no_grad():
                t_feat = block(t_feat)
            loss = loss + F.l1_loss(g_feat, t_feat)
        return loss / len(self.slices)


def lsgan_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Least-Squares GAN discriminator loss."""
    real_loss = F.mse_loss(real_logits, torch.ones_like(real_logits))
    fake_loss = F.mse_loss(fake_logits, torch.zeros_like(fake_logits))
    return 0.5 * (real_loss + fake_loss)


def lsgan_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Least-Squares GAN generator loss."""
    return 0.5 * F.mse_loss(fake_logits, torch.ones_like(fake_logits))


def hinge_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Hinge GAN discriminator loss."""
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def hinge_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Hinge GAN generator loss."""
    return -fake_logits.mean()


def sample_target_age_groups(
    source_groups: torch.Tensor,
    num_groups: int,
    allow_same_prob: float = 0.15,
) -> torch.Tensor:
    """Sample target age group indices, usually distinct from source_groups."""
    bsz = source_groups.shape[0]
    targets = torch.randint(0, num_groups, (bsz,), device=source_groups.device)
    if num_groups > 1:
        same_mask = targets == source_groups
        keep_same = torch.rand(bsz, device=source_groups.device) < allow_same_prob
        redraw = same_mask & (~keep_same)
        if redraw.any():
            offset = torch.randint(1, num_groups, (int(redraw.sum().item()),), device=source_groups.device)
            targets[redraw] = (source_groups[redraw] + offset) % num_groups
    return targets
