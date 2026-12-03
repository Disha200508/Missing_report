"""Training script for Re-Aging GAN (RAGAN) on UTKFace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.losses import (
    PerceptualIdentityLoss,
    hinge_d_loss,
    hinge_g_loss,
    sample_target_age_groups,
)
from common.utils import (
    build_dataloader,
    resolve_device,
    save_checkpoint,
    save_sample_grid,
    set_seed,
)
from models.ragan.model import RAGANDiscriminator, RAGANGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Re-Aging GAN (RAGAN) on UTKFace.")
    parser.add_argument("--data-path", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "metadata.csv"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "ragan"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-age-groups", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lambda-cycle", type=float, default=10.0)
    parser.add_argument("--lambda-recon", type=float, default=10.0)
    parser.add_argument("--lambda-id", type=float, default=5.0)
    parser.add_argument("--lambda-age", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0, help="Limit steps per epoch (0 = full epoch).")
    parser.add_argument("--no-pretrained-vgg", action="store_true", help="Do not download VGG19 ImageNet weights.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny synthetic-data verification pass.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.smoke_test:
        args.image_size = 64
        args.batch_size = 4
        args.epochs = 1
        args.max_steps_per_epoch = 2
        args.no_pretrained_vgg = True

    loader = build_dataloader(
        data_path=args.data_path,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split="train",
        smoke_test=args.smoke_test,
        num_groups=args.num_age_groups,
    )

    G = RAGANGenerator(num_age_groups=args.num_age_groups, base_channels=32 if args.smoke_test else 64).to(device)
    D = RAGANDiscriminator(num_age_groups=args.num_age_groups, base_channels=32 if args.smoke_test else 64).to(device)
    id_loss_fn = PerceptualIdentityLoss(use_pretrained=not args.no_pretrained_vgg).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RAGAN] device={device} | samples={len(loader.dataset)} | image_size={args.image_size}")

    for epoch in range(1, args.epochs + 1):
        G.train()
        D.train()
        pbar = tqdm(enumerate(loader, start=1), total=len(loader), desc=f"RAGAN Epoch {epoch}/{args.epochs}")
        for step, batch in pbar:
            real_img = batch["image"].to(device)
            src_age = batch["age_group"].to(device)
            tgt_age = sample_target_age_groups(src_age, args.num_age_groups)

            # 1. Update Discriminator
            with torch.no_grad():
                fake_img = G(real_img, tgt_age)
            real_adv, real_age_logits = D(real_img, src_age)
            fake_adv, _ = D(fake_img, tgt_age)
            d_adv = hinge_d_loss(real_adv, fake_adv)
            d_age = F.cross_entropy(real_age_logits, src_age)
            loss_d = d_adv + args.lambda_age * d_age

            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # 2. Update Generator
            gen_tgt = G(real_img, tgt_age)
            fake_adv_g, fake_age_logits = D(gen_tgt, tgt_age)
            g_adv = hinge_g_loss(fake_adv_g)
            g_age = F.cross_entropy(fake_age_logits, tgt_age)

            cycle_img = G(gen_tgt, src_age)
            g_cycle = F.l1_loss(cycle_img, real_img)

            self_img = G(real_img, src_age)
            g_recon = F.l1_loss(self_img, real_img)

            g_id = id_loss_fn(gen_tgt, real_img)

            loss_g = (
                g_adv
                + args.lambda_age * g_age
                + args.lambda_cycle * g_cycle
                + args.lambda_recon * g_recon
                + args.lambda_id * g_id
            )

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            pbar.set_postfix(
                d_loss=f"{loss_d.item():.3f}",
                g_loss=f"{loss_g.item():.3f}",
                cyc=f"{g_cycle.item():.3f}",
            )
            if args.max_steps_per_epoch > 0 and step >= args.max_steps_per_epoch:
                break

        with torch.no_grad():
            G.eval()
            sample_in = real_img[:4]
            sample_ages = torch.arange(min(4, args.num_age_groups), device=device)
            # Re-age the first 4 faces across target age groups
            preview = torch.cat([sample_in, G(sample_in, sample_ages)], dim=0)
            save_sample_grid(preview, out_dir / "samples" / f"epoch_{epoch:03d}.png", nrow=4)

        save_checkpoint(
            {
                "epoch": epoch,
                "G": G.state_dict(),
                "D": D.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "args": vars(args),
            },
            out_dir / "checkpoints" / f"ragan_epoch_{epoch:03d}.pt",
        )

    print(f"[RAGAN] Finished. Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
