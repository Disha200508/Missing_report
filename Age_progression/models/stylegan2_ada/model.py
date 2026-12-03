"""Pure-PyTorch StyleGAN2 Generator & Conditional Residual Discriminator."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EqualizedLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias_init: float = 0.0, lr_mul: float = 1.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / lr_mul)
        self.bias = nn.Parameter(torch.full((out_dim,), float(bias_init)))
        self.scale = (1.0 / math.sqrt(in_dim)) * lr_mul
        self.lr_mul = lr_mul

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.scale, self.bias * self.lr_mul)


class MappingNetwork(nn.Module):
    """Maps latent z (+ optional age-group condition) -> intermediate style w."""

    def __init__(
        self,
        z_dim: int = 256,
        w_dim: int = 256,
        num_classes: int = 5,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed = nn.Embedding(num_classes, z_dim) if num_classes > 0 else None

        in_dim = z_dim * 2 if num_classes > 0 else z_dim
        layers: list[nn.Module] = []
        for idx in range(num_layers):
            layers.append(EqualizedLinear(in_dim if idx == 0 else w_dim, w_dim, lr_mul=0.01))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        z_norm = z * torch.rsqrt(torch.mean(z ** 2, dim=1, keepdim=True) + 1e-8)
        if self.embed is not None:
            if c is None:
                c = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
            c_emb = self.embed(c)
            c_emb = c_emb * torch.rsqrt(torch.mean(c_emb ** 2, dim=1, keepdim=True) + 1e-8)
            x = torch.cat([z_norm, c_emb], dim=1)
        else:
            x = z_norm
        return self.net(x)


class ModulatedConv2d(nn.Module):
    """StyleGAN2 weight-modulated and demodulated convolution."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        w_dim: int,
        demodulate: bool = True,
        up: bool = False,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        self.up = up
        self.padding = kernel_size // 2

        self.weight = nn.Parameter(torch.randn(1, out_ch, in_ch, kernel_size, kernel_size))
        self.scale = 1.0 / math.sqrt(in_ch * kernel_size * kernel_size)
        self.affine = EqualizedLinear(w_dim, in_ch, bias_init=1.0)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.up:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        b, _, h, w_spatial = x.shape
        style = self.affine(w).view(b, 1, self.in_ch, 1, 1)
        weight = self.weight * self.scale * style

        if self.demodulate:
            d = torch.rsqrt((weight ** 2).sum(dim=(2, 3, 4), keepdim=True) + 1e-8)
            weight = weight * d

        x = x.reshape(1, b * self.in_ch, h, w_spatial)
        weight = weight.reshape(b * self.out_ch, self.in_ch, self.kernel_size, self.kernel_size)
        out = F.conv2d(x, weight, padding=self.padding, groups=b)
        return out.reshape(b, self.out_ch, h, w_spatial)


class StyleBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, w_dim: int, up: bool = True) -> None:
        super().__init__()
        self.conv1 = ModulatedConv2d(in_ch, out_ch, kernel_size=3, w_dim=w_dim, demodulate=True, up=up)
        self.noise1 = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
        self.bias1 = nn.Parameter(torch.zeros(1, out_ch, 1, 1))

        self.conv2 = ModulatedConv2d(out_ch, out_ch, kernel_size=3, w_dim=w_dim, demodulate=True, up=False)
        self.noise2 = nn.Parameter(torch.zeros(1, out_ch, 1, 1))
        self.bias2 = nn.Parameter(torch.zeros(1, out_ch, 1, 1))

        self.to_rgb = ModulatedConv2d(out_ch, 3, kernel_size=1, w_dim=w_dim, demodulate=False, up=False)
        self.rgb_bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, w: torch.Tensor, rgb: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x, w)
        x = F.leaky_relu(x + self.noise1 * torch.randn(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) + self.bias1, 0.2, inplace=True)

        x = self.conv2(x, w)
        x = F.leaky_relu(x + self.noise2 * torch.randn(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) + self.bias2, 0.2, inplace=True)

        delta_rgb = self.to_rgb(x, w) + self.rgb_bias
        if rgb is None:
            rgb = delta_rgb
        else:
            rgb = F.interpolate(rgb, scale_factor=2, mode="bilinear", align_corners=False) + delta_rgb
        return x, rgb


class StyleGAN2Generator(nn.Module):
    """StyleGAN2 Synthesis + Mapping Generator supporting arbitrary power-of-2 resolutions >= 32."""

    def __init__(
        self,
        resolution: int = 128,
        z_dim: int = 256,
        w_dim: int = 256,
        num_classes: int = 5,
        base_channels: int = 32,
        max_channels: int = 256,
    ) -> None:
        super().__init__()
        if resolution < 32 or (resolution & (resolution - 1)) != 0:
            raise ValueError(f"resolution must be a power of 2 >= 32, got {resolution}")
        self.resolution = resolution
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.mapping = MappingNetwork(z_dim=z_dim, w_dim=w_dim, num_classes=num_classes)

        log2_res = int(math.log2(resolution))
        ch_map = {res_exp: min(max_channels, base_channels * (2 ** (log2_res - res_exp))) for res_exp in range(2, log2_res + 1)}

        self.const = nn.Parameter(torch.randn(1, ch_map[2], 4, 4))
        self.init_block = StyleBlock(ch_map[2], ch_map[2], w_dim=w_dim, up=False)
        self.blocks = nn.ModuleList(
            [StyleBlock(ch_map[exp - 1], ch_map[exp], w_dim=w_dim, up=True) for exp in range(3, log2_res + 1)]
        )

    def forward(self, z: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        w = self.mapping(z, c)
        x = self.const.expand(z.shape[0], -1, -1, -1)
        x, rgb = self.init_block(x, w, None)
        for block in self.blocks:
            x, rgb = block(x, w, rgb)
        return torch.tanh(rgb)


class DiscriminatorBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.conv1(x), 0.2, inplace=True)
        h = F.leaky_relu(self.conv2(h), 0.2, inplace=True)
        return (h + self.skip(x)) * (1.0 / math.sqrt(2.0))


class StyleGAN2Discriminator(nn.Module):
    """Residual StyleGAN2 discriminator with minibatch stddev and optional class projection."""

    def __init__(
        self,
        resolution: int = 128,
        num_classes: int = 5,
        base_channels: int = 32,
        max_channels: int = 256,
    ) -> None:
        super().__init__()
        log2_res = int(math.log2(resolution))
        ch_map = {res_exp: min(max_channels, base_channels * (2 ** (log2_res - res_exp))) for res_exp in range(2, log2_res + 1)}

        self.from_rgb = nn.Sequential(
            nn.Conv2d(3, ch_map[log2_res], kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.blocks = nn.ModuleList(
            [DiscriminatorBlock(ch_map[exp], ch_map[exp - 1]) for exp in range(log2_res, 2, -1)]
        )
        final_ch = ch_map[2]
        self.final_conv = nn.Sequential(
            nn.Conv2d(final_ch + 1, final_ch, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Sequential(
            EqualizedLinear(final_ch * 4 * 4, final_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out = EqualizedLinear(final_ch, 1 if num_classes <= 0 else num_classes)
        self.num_classes = num_classes

    def _minibatch_stddev(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if b > 1:
            std = torch.sqrt(x.var(dim=0, unbiased=False) + 1e-8).mean()
        else:
            std = torch.zeros((), device=x.device, dtype=x.dtype)
        return torch.cat([x, std.expand(b, 1, h, w)], dim=1)

    def forward(self, image: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        x = self.from_rgb(image)
        for block in self.blocks:
            x = block(x)
        x = self.final_conv(self._minibatch_stddev(x))
        x = self.fc(x.flatten(1))
        logits = self.out(x)
        if self.num_classes > 0 and c is not None:
            return logits.gather(1, c.view(-1, 1))
        return logits[:, :1]
