"""Standalone PyTorch StyleGAN2-ADA training script for UTKFace."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.utils import (
    build_dataloader,
    resolve_device,
    save_checkpoint,
    save_sample_grid,
    set_seed,
)
from models.stylegan2_ada.augment import AdaptiveAugmentPipe
from models.stylegan2_ada.model import StyleGAN2Discriminator, StyleGAN2Generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train StyleGAN2-ADA on UTKFace.")
    parser.add_argument("--data-path", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "metadata.csv"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "stylegan2_ada"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-age-groups", type=int, default=5, help="Set 0 for unconditional training.")
    parser.add_argument("--z-dim", type=int, default=256)
    parser.add_argument("--w-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--r1-gamma", type=float, default=10.0)
    parser.add_argument("--r1-interval", type=int, default=16)
    parser.add_argument("--ada-target", type=float, default=0.6)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p, 1.0 - decay)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.smoke_test:
        args.image_size = 64
        args.batch_size = 4
        args.epochs = 1
        args.z_dim = 64
        args.w_dim = 64
        args.r1_interval = 1
        args.max_steps_per_epoch = 2

    loader = build_dataloader(
        data_path=args.data_path,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split="train",
        smoke_test=args.smoke_test,
        num_groups=max(1, args.num_age_groups),
    )

    base_ch = 16 if args.smoke_test else 32
    max_ch = 128 if args.smoke_test else 256
    G = StyleGAN2Generator(
        resolution=args.image_size,
        z_dim=args.z_dim,
        w_dim=args.w_dim,
        num_classes=args.num_age_groups,
        base_channels=base_ch,
        max_channels=max_ch,
    ).to(device)
    G_ema = copy.deepcopy(G).eval()
    D = StyleGAN2Discriminator(
        resolution=args.image_size,
        num_classes=args.num_age_groups,
        base_channels=base_ch,
        max_channels=max_ch,
    ).to(device)
    ada = AdaptiveAugmentPipe(initial_p=0.0, target_rt=args.ada_target).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.0, 0.99))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_z = torch.randn(8, args.z_dim, device=device)
    fixed_c = (
        torch.arange(8, device=device) % args.num_age_groups
        if args.num_age_groups > 0
        else None
    )

    print(f"[StyleGAN2-ADA] device={device} | samples={len(loader.dataset)} | res={args.image_size}")

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        G.train()
        D.train()
        pbar = tqdm(enumerate(loader, start=1), total=len(loader), desc=f"StyleGAN2-ADA Epoch {epoch}/{args.epochs}")
        for step, batch in pbar:
            global_step += 1
            real_img = batch["image"].to(device)
            c = batch["age_group"].to(device) if args.num_age_groups > 0 else None
            bsz = real_img.shape[0]

            # 1. Discriminator update with ADA
            z = torch.randn(bsz, args.z_dim, device=device)
            with torch.no_grad():
                fake_img = G(z, c)
            real_aug = ada(real_img)
            fake_aug = ada(fake_img)

            real_logits = D(real_aug, c)
            fake_logits = D(fake_aug, c)
            d_loss = F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()

            # Lazy R1 regularization
            if global_step % args.r1_interval == 0:
                real_req = real_img.detach().requires_grad_(True)
                r1_logits = D(real_req, c)
                grad_real = torch.autograd.grad(
                    outputs=r1_logits.sum(),
                    inputs=real_req,
                    create_graph=True,
                )[0]
                r1_penalty = grad_real.square().sum(dim=(1, 2, 3)).mean()
                d_loss = d_loss + (0.5 * args.r1_gamma * args.r1_interval) * r1_penalty

            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            rt = ada.update_p(real_logits, batch_size=bsz)

            # 2. Generator update (non-saturating logistic loss through ADA)
            z_g = torch.randn(bsz, args.z_dim, device=device)
            gen_img = G(z_g, c)
            g_logits = D(ada(gen_img), c)
            g_loss = F.softplus(-g_logits).mean()

            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
            update_ema(G_ema, G, decay=0.999)

            pbar.set_postfix(
                d=f"{d_loss.item():.3f}",
                g=f"{g_loss.item():.3f}",
                ada_p=f"{ada.p.item():.3f}",
                rt=f"{rt:.2f}",
            )
            if args.max_steps_per_epoch > 0 and step >= args.max_steps_per_epoch:
                break

        with torch.no_grad():
            G_ema.eval()
            samples = G_ema(fixed_z, fixed_c)
            save_sample_grid(samples, out_dir / "samples" / f"epoch_{epoch:03d}.png", nrow=4)

        save_checkpoint(
            {
                "epoch": epoch,
                "G": G.state_dict(),
                "G_ema": G_ema.state_dict(),
                "D": D.state_dict(),
                "ada_p": float(ada.p.item()),
                "args": vars(args),
            },
            out_dir / "checkpoints" / f"stylegan2_ada_epoch_{epoch:03d}.pt",
        )

    print(f"[StyleGAN2-ADA] Finished. Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
