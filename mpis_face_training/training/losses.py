"""Margin-based classification heads: ArcFace and AdaFace.

Why not triplet / contrastive loss: with a few thousand identities and small batches,
triplet training very easily collapses (every face maps to almost the same vector).
Margin softmax over all training identities is what every modern face model uses.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFace(nn.Module):
    """Additive angular margin: logit = s * cos(theta + m) for the true class."""

    def __init__(self, emb_dim, num_classes, s=64.0, m=0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.normal_(self.weight, std=0.01)
        self.s, self.m = s, m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb, labels):
        cosine = F.linear(F.normalize(emb), F.normalize(self.weight)).float().clamp(-1 + 1e-7, 1 - 1e-7)
        target = cosine.gather(1, labels.view(-1, 1))
        sine = torch.sqrt(1.0 - target * target)
        phi = target * self.cos_m - sine * self.sin_m
        phi = torch.where(target > self.th, phi, target - self.mm)  # keep monotonic past pi - m
        logits = cosine.scatter(1, labels.view(-1, 1), phi)
        return F.cross_entropy(logits * self.s, labels)


class AdaFace(nn.Module):
    """Quality-adaptive margin (Kim et al., CVPR 2022).

    The feature norm is used as an image-quality proxy: blurry / low-resolution faces get
    a softer margin, so the model is not forced to over-fit unrecognisable images.
    Good for CCTV-style sightings.
    """

    def __init__(self, emb_dim, num_classes, s=64.0, m=0.4, h=0.333, t_alpha=0.01):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.normal_(self.weight, std=0.01)
        self.s, self.m, self.h, self.t_alpha = s, m, h, t_alpha
        self.eps = 1e-3
        self.register_buffer("batch_mean", torch.ones(1) * 20)
        self.register_buffer("batch_std", torch.ones(1) * 100)

    def forward(self, emb, labels):
        emb = emb.float()
        norms = emb.norm(dim=1, keepdim=True)
        cosine = F.linear(emb / norms.clamp_min(1e-6), F.normalize(self.weight.float()))
        cosine = cosine.clamp(-1 + self.eps, 1 - self.eps)

        safe = norms.clamp(0.001, 100).detach()
        with torch.no_grad():
            mean, std = safe.mean(), safe.std()
            self.batch_mean.mul_(1 - self.t_alpha).add_(self.t_alpha * mean)
            self.batch_std.mul_(1 - self.t_alpha).add_(self.t_alpha * std)
        scaler = ((safe - self.batch_mean) / (self.batch_std + self.eps) * self.h).clamp(-1, 1)

        one_hot = torch.zeros_like(cosine).scatter_(1, labels.view(-1, 1), 1.0)
        # angular part
        theta = cosine.acos()
        theta = (theta + one_hot * (-self.m * scaler)).clamp(self.eps, math.pi - self.eps)
        cosine = theta.cos()
        # additive part
        cosine = cosine - one_hot * (self.m + self.m * scaler)
        return F.cross_entropy(cosine * self.s, labels)


def build_head(name, emb_dim, num_classes):
    name = name.lower()
    if name == "arcface":
        return ArcFace(emb_dim, num_classes)
    if name == "adaface":
        return AdaFace(emb_dim, num_classes)
    raise ValueError(f"unknown loss {name!r}")
