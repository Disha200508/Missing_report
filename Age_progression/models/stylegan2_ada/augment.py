"""Differentiable Adaptive Discriminator Augmentation (ADA) for StyleGAN2-ADA."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveAugmentPipe(nn.Module):
    """Differentiable image augmentations controlled by adaptive probability `p` in [0, 1]."""

    def __init__(self, initial_p: float = 0.0, target_rt: float = 0.6, speed: float = 0.05) -> None:
        super().__init__()
        self.register_buffer("p", torch.tensor(float(initial_p)))
        self.target_rt = target_rt
        self.speed = speed

    @torch.no_grad()
    def update_p(self, real_logits: torch.Tensor, batch_size: int, ada_kimg: int = 500) -> float:
        """Adjust augmentation probability `p` based on real-image discriminator sign heuristic."""
        rt = real_logits.sign().mean().item()
        adjust = math.copysign(1.0, rt - self.target_rt) * (batch_size / (ada_kimg * 1000.0)) * 100.0
        new_p = float(min(0.85, max(0.0, self.p.item() + adjust * self.speed)))
        self.p.fill_(new_p)
        return rt

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        p = float(self.p.item())
        if p <= 1e-6:
            return images

        x = images
        b, _, h, w = x.shape
        device = x.device

        # 1. Random horizontal flip
        flip_mask = (torch.rand(b, 1, 1, 1, device=device) < p).float()
        x = x * (1.0 - flip_mask) + torch.flip(x, dims=[3]) * flip_mask

        # 2. Random affine (small rotation + scale + translation) via grid_sample
        apply_geom = torch.rand(b, device=device) < p
        if apply_geom.any():
            theta = torch.zeros(b, 2, 3, device=device)
            theta[:, 0, 0] = 1.0
            theta[:, 1, 1] = 1.0

            angle = (torch.rand(b, device=device) * 2.0 - 1.0) * (math.pi / 12.0) * apply_geom.float()
            scale = 1.0 + (torch.rand(b, device=device) * 0.2 - 0.1) * apply_geom.float()
            tx = (torch.rand(b, device=device) * 0.16 - 0.08) * apply_geom.float()
            ty = (torch.rand(b, device=device) * 0.16 - 0.08) * apply_geom.float()

            cos_a = torch.cos(angle) * scale
            sin_a = torch.sin(angle) * scale
            theta[:, 0, 0] = cos_a
            theta[:, 0, 1] = -sin_a
            theta[:, 0, 2] = tx
            theta[:, 1, 0] = sin_a
            theta[:, 1, 1] = cos_a
            theta[:, 1, 2] = ty

            grid = F.affine_grid(theta, x.size(), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

        # 3. Random brightness & contrast jitter
        apply_color = (torch.rand(b, 1, 1, 1, device=device) < p).float()
        brightness = (torch.rand(b, 1, 1, 1, device=device) * 0.3 - 0.15) * apply_color
        contrast = 1.0 + (torch.rand(b, 1, 1, 1, device=device) * 0.3 - 0.15) * apply_color
        x = (x * contrast + brightness).clamp(-1.0, 1.0)

        # 4. Random cutout
        apply_cut = torch.rand(b, device=device) < (p * 0.5)
        if apply_cut.any():
            cut_h = max(4, h // 4)
            cut_w = max(4, w // 4)
            mask = torch.ones_like(x)
            for idx in torch.where(apply_cut)[0]:
                cy = int(torch.randint(0, max(1, h - cut_h + 1), (1,)).item())
                cx = int(torch.randint(0, max(1, w - cut_w + 1), (1,)).item())
                mask[idx, :, cy : cy + cut_h, cx : cx + cut_w] = 0.0
            x = x * mask

        return x
