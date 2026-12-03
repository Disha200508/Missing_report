"""Re-Aging GAN (RAGAN) generator and conditional age-projection discriminator."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AgeModulatedResBlock(nn.Module):
    """Residual block modulated by a personalized target-age conditioning vector (AdaIN/FiLM)."""

    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(channels, affine=False)
        self.film1 = nn.Linear(cond_dim, channels * 2)

        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(channels, affine=False)
        self.film2 = nn.Linear(cond_dim, channels * 2)

    def _apply_film(self, h: torch.Tensor, cond: torch.Tensor, norm: nn.Module, film: nn.Linear) -> torch.Tensor:
        h = norm(h)
        gamma, beta = film(cond).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return h * (1.0 + gamma) + beta

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = F.leaky_relu(self._apply_film(h, cond, self.norm1, self.film1), 0.2, inplace=True)
        h = self.conv2(h)
        h = self._apply_film(h, cond, self.norm2, self.film2)
        return x + h


class RAGANGenerator(nn.Module):
    """Encoder -> Personalized Age-Modulated Residual Bottleneck -> Decoder."""

    def __init__(self, num_age_groups: int = 5, base_channels: int = 64, num_res_blocks: int = 4) -> None:
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        cond_dim = c3

        self.age_embed = nn.Sequential(
            nn.Embedding(num_age_groups, 64),
            nn.Linear(64, cond_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )
        # Personalization adapter combines global identity features with target age code
        self.personalize = nn.Sequential(
            nn.Linear(c3 + cond_dim, cond_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=7, padding=3),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c3, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.res_blocks = nn.ModuleList([AgeModulatedResBlock(c3, cond_dim) for _ in range(num_res_blocks)])

        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c3, c2, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(c2, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2 * 2, c1, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(c1, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out_conv = nn.Conv2d(c1 * 2, 3, kernel_size=7, padding=3)

    def forward(self, image: torch.Tensor, target_age_group: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(image)
        e2 = self.enc2(e1)
        h = self.enc3(e2)

        id_ctx = F.adaptive_avg_pool2d(h, 1).flatten(1)
        age_code = self.age_embed(target_age_group)
        cond = self.personalize(torch.cat([id_ctx, age_code], dim=1))

        for block in self.res_blocks:
            h = block(h, cond)

        d2 = self.dec2(h)
        d1 = self.dec1(torch.cat([d2, e2], dim=1))
        return torch.tanh(self.out_conv(torch.cat([d1, e1], dim=1)))


class RAGANDiscriminator(nn.Module):
    """Spectral-normalized PatchGAN discriminator with projection age conditioning & age classifier."""

    def __init__(self, num_age_groups: int = 5, base_channels: int = 64) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.backbone = nn.Sequential(
            sn(nn.Conv2d(3, c1, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.adv_head = sn(nn.Conv2d(c4, 1, kernel_size=3, padding=1))
        self.proj_embed = sn(nn.Embedding(num_age_groups, c4))
        self.age_cls_head = sn(nn.Linear(c4, num_age_groups))

    def forward(self, image: torch.Tensor, age_group: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(image)
        pooled = feat.sum(dim=(2, 3))
        proj = (pooled * self.proj_embed(age_group)).sum(dim=1, keepdim=True)
        patch_logits = self.adv_head(feat).mean(dim=(2, 3)) + proj
        age_logits = self.age_cls_head(F.adaptive_avg_pool2d(feat, 1).flatten(1))
        return patch_logits, age_logits
