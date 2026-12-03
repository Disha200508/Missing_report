"""Training script for IPCGAN on UTKFace."""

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
    lsgan_d_loss,
    lsgan_g_loss,
    sample_target_age_groups,
)
from common.utils import (
    build_dataloader,
    resolve_device,
    save_checkpoint,
    save_sample_grid,
    set_seed,
)
from models.ipcgan.model import IPCGANAgeClassifier, IPCGANDiscriminator, IPCGANGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train IPCGAN on UTKFace.")
    parser.add_argument("--data-path", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "metadata.csv"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "ipcgan"))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-age-groups", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--classifier-pretrain-epochs", type=int, default=5, help="Epochs to pretrain age classifier before GAN updates.")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lambda-id", type=float, default=10.0)
    parser.add_argument("--lambda-age", type=float, default=5.0)
    parser.add_argument("--lambda-l1", type=float, default=2.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--no-pretrained-vgg", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def pretrain_age_classifier(
    classifier: IPCGANAgeClassifier,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    max_steps: int,
) -> None:
    if epochs <= 0:
        return
    opt_c = torch.optim.Adam(classifier.parameters(), lr=lr)
    classifier.train()
    for ep in range(1, epochs + 1):
        pbar = tqdm(enumerate(loader, start=1), total=len(loader), desc=f"IPCGAN AgeCls Pretrain {ep}/{epochs}")
        for step, batch in pbar:
            img = batch["image"].to(device)
            age = batch["age_group"].to(device)
            loss = F.cross_entropy(classifier(img), age)
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            opt_c.step()
            pbar.set_postfix(cls_loss=f"{loss.item():.3f}")
            if max_steps > 0 and step >= max_steps:
                break


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.smoke_test:
        args.image_size = 64
        args.batch_size = 4
        args.epochs = 1
        args.classifier_pretrain_epochs = 1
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

    base_ch = 32 if args.smoke_test else 64
    G = IPCGANGenerator(num_age_groups=args.num_age_groups, base_channels=base_ch, num_res_blocks=3 if args.smoke_test else 6).to(device)
    D = IPCGANDiscriminator(num_age_groups=args.num_age_groups, base_channels=base_ch).to(device)
    age_cls = IPCGANAgeClassifier(num_age_groups=args.num_age_groups, base_channels=base_ch // 2).to(device)
    id_loss_fn = PerceptualIdentityLoss(use_pretrained=not args.no_pretrained_vgg).to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[IPCGAN] device={device} | samples={len(loader.dataset)} | image_size={args.image_size}")

    pretrain_age_classifier(
        age_cls,
        loader,
        device=device,
        epochs=args.classifier_pretrain_epochs,
        lr=args.lr,
        max_steps=args.max_steps_per_epoch,
    )

    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_c = torch.optim.Adam(age_cls.parameters(), lr=args.lr * 0.5)

    for epoch in range(1, args.epochs + 1):
        G.train()
        D.train()
        age_cls.train()
        pbar = tqdm(enumerate(loader, start=1), total=len(loader), desc=f"IPCGAN Epoch {epoch}/{args.epochs}")
        for step, batch in pbar:
            real_img = batch["image"].to(device)
            src_age = batch["age_group"].to(device)
            tgt_age = sample_target_age_groups(src_age, args.num_age_groups)

            # 1. Update Age Classifier on real samples
            cls_loss = F.cross_entropy(age_cls(real_img), src_age)
            opt_c.zero_grad(set_to_none=True)
            cls_loss.backward()
            opt_c.step()

            # 2. Update Conditional PatchGAN Discriminator (LSGAN)
            with torch.no_grad():
                fake_img = G(real_img, tgt_age)
            real_logits = D(real_img, src_age)
            fake_logits = D(fake_img, tgt_age)
            loss_d = lsgan_d_loss(real_logits, fake_logits)

            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # 3. Update Generator (Adversarial + Identity Perceptual + Target Age + L1)
            gen_img = G(real_img, tgt_age)
            g_adv = lsgan_g_loss(D(gen_img, tgt_age))
            g_id = id_loss_fn(gen_img, real_img)
            g_age = F.cross_entropy(age_cls(gen_img), tgt_age)
            g_l1 = F.l1_loss(gen_img, real_img)

            loss_g = g_adv + args.lambda_id * g_id + args.lambda_age * g_age + args.lambda_l1 * g_l1

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            pbar.set_postfix(
                d_loss=f"{loss_d.item():.3f}",
                g_loss=f"{loss_g.item():.3f}",
                age=f"{g_age.item():.3f}",
            )
            if args.max_steps_per_epoch > 0 and step >= args.max_steps_per_epoch:
                break

        with torch.no_grad():
            G.eval()
            sample_in = real_img[:4]
            sample_ages = torch.arange(min(4, args.num_age_groups), device=device)
            preview = torch.cat([sample_in, G(sample_in, sample_ages)], dim=0)
            save_sample_grid(preview, out_dir / "samples" / f"epoch_{epoch:03d}.png", nrow=4)

        save_checkpoint(
            {
                "epoch": epoch,
                "G": G.state_dict(),
                "D": D.state_dict(),
                "age_cls": age_cls.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "args": vars(args),
            },
            out_dir / "checkpoints" / f"ipcgan_epoch_{epoch:03d}.pt",
        )

    print(f"[IPCGAN] Finished. Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
