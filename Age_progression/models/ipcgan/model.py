"""IPCGAN generator, conditional PatchGAN discriminator, and auxiliary age classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def expand_age_condition(age_group: torch.Tensor, num_groups: int, height: int, width: int) -> torch.Tensor:
    """Create one-hot spatial condition maps of shape (B, num_groups, H, W)."""
    one_hot = F.one_hot(age_group, num_classes=num_groups).float()
    return one_hot.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, height, width)


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class IPCGANGenerator(nn.Module):
    """Conditional encoder-decoder ResNet generator taking image + spatial age one-hot maps."""

    def __init__(self, num_age_groups: int = 5, base_channels: int = 64, num_res_blocks: int = 6) -> None:
        super().__init__()
        self.num_age_groups = num_age_groups
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        layers: list[nn.Module] = [
            nn.Conv2d(3 + num_age_groups, c1, kernel_size=7, padding=3, bias=False),
            nn.InstanceNorm2d(c1, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c2, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c3, affine=True),
            nn.ReLU(inplace=True),
        ]
        layers.extend(ResBlock(c3) for _ in range(num_res_blocks))
        layers.extend(
            [
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(c3, c2, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(c2, affine=True),
                nn.ReLU(inplace=True),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(c2, c1, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm2d(c1, affine=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(c1, 3, kernel_size=7, padding=3),
                nn.Tanh(),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, target_age_group: torch.Tensor) -> torch.Tensor:
        _, _, h, w = image.shape
        cond = expand_age_condition(target_age_group, self.num_age_groups, h, w)
        return self.net(torch.cat([image, cond], dim=1))


class IPCGANDiscriminator(nn.Module):
    """Conditional PatchGAN discriminator for LSGAN adversarial training."""

    def __init__(self, num_age_groups: int = 5, base_channels: int = 64) -> None:
        super().__init__()
        self.num_age_groups = num_age_groups
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.net = nn.Sequential(
            nn.Conv2d(3 + num_age_groups, c1, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c3, c4, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c4, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, image: torch.Tensor, age_group: torch.Tensor) -> torch.Tensor:
        _, _, h, w = image.shape
        cond = expand_age_condition(age_group, self.num_age_groups, h, w)
        return self.net(torch.cat([image, cond], dim=1))


class IPCGANAgeClassifier(nn.Module):
    """Age-group classifier supervising target age synthesis in IPCGAN."""

    def __init__(self, num_age_groups: int = 5, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(c4, num_age_groups)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feat = F.adaptive_avg_pool2d(self.features(image), 1).flatten(1)
        return self.classifier(feat)
