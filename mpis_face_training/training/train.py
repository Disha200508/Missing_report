"""Train / fine-tune the MPIS face-matching model (IResNet + ArcFace/AdaFace).

Typical runs (Kaggle / Colab GPU):

  # A) RECOMMENDED: fine-tune an official pretrained ArcFace R50 on your own extra data
  python training/train.py \
      --data /kaggle/input/casia-webface-112 data/aligned/imfdb data/aligned/cacd \
      --pretrained weights/ms1mv3_r50_backbone.pth --arch r50 \
      --val-dir /kaggle/input/casia-webface-112 --epochs 6 --batch-size 128 --out runs/r50_ft

  # B) from scratch on CASIA-WebFace (slower, ~20 epochs)
  python training/train.py --data /kaggle/input/casia-webface-112 --arch r50 \
      --val-dir /kaggle/input/casia-webface-112 --epochs 20 --out runs/r50_scratch

The best checkpoint is written to <out>/best.pt (+ a copy named arcface_model.pt that the
Flask backend loads directly).
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

from datasets import FaceTrainSet, load_bin  # noqa: E402
from iresnet import build_iresnet  # noqa: E402
from losses import build_head  # noqa: E402
from metrics import kfold_accuracy, tar_at_fmr  # noqa: E402

VAL_NAMES = ["lfw", "cfp_fp", "agedb_30", "calfw", "cplfw"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True,
                   help="training sources: InsightFace rec folders and/or aligned image folders")
    p.add_argument("--val-dir", default=None, help="folder containing lfw.bin, agedb_30.bin, ...")
    p.add_argument("--val-bins", nargs="*", default=[], help="explicit .bin files (in addition to --val-dir)")
    p.add_argument("--arch", default="r50", choices=["r18", "r34", "r50", "r100"])
    p.add_argument("--pretrained", default=None, help="InsightFace backbone.pth to start from")
    p.add_argument("--loss", default="arcface", choices=["arcface", "adaface"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None, help="head LR (default: 0.1*bs/512 scratch, 0.02 fine-tune)")
    p.add_argument("--backbone-lr-mult", type=float, default=None,
                   help="backbone LR = lr * this (default 1.0 scratch, 0.1 fine-tune)")
    p.add_argument("--freeze-epochs", type=int, default=None,
                   help="epochs with frozen backbone so the new head warms up (default 0 scratch, 1 fine-tune)")
    p.add_argument("--warmup-epochs", type=float, default=None)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lowq-prob", type=float, default=0.2, help="prob. of CCTV-style degradation augmentation")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="runs/exp")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="debug: cap steps per epoch")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def embed_tensor_batch(model, imgs, device, bs=256):
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = imgs[i:i + bs].to(device)
        e = model(x) + model(torch.flip(x, dims=[3]))  # flip test-time augmentation
        out.append(F.normalize(e.float(), dim=1).cpu())
    return torch.cat(out)


def evaluate_bins(model, val_sets, device):
    res = {}
    for name, (imgs, issame) in val_sets.items():
        emb = embed_tensor_batch(model, imgs, device)
        a, b = emb[0::2], emb[1::2]
        dist = (1 - (a * b).sum(1)).numpy()
        acc, std, thr = kfold_accuracy(dist, issame)
        tar, _ = tar_at_fmr(dist, issame, 1e-2)
        res[name] = {"acc": acc, "std": std, "thr": thr, "tar@fmr1e-2": tar}
    return res


# ---------------------------------------------------------------- helpers
def set_backbone_trainable(model, trainable):
    for n, p in model.named_parameters():
        p.requires_grad = trainable and n != "features.weight"


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def save_ckpt(path, model, args, threshold, val, extra=None, half=False):
    ck = {
        "format": "mpis-arcface-v1",
        "arch": args.arch,
        "loss": args.loss,
        "input_size": 112,
        "normalize": "(x/255-0.5)/0.5 RGB, 5-point ArcFace alignment",
        "threshold": float(threshold) if threshold is not None else None,
        "val": val,
        "model": {k: (v.detach().cpu().half() if half and v.is_floating_point() else v.detach().cpu().float()
                      if v.is_floating_point() else v.detach().cpu())
                  for k, v in model.state_dict().items()},
    }
    if extra:
        ck.update(extra)
    torch.save(ck, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    finetune = args.pretrained is not None
    if args.lr is None:
        args.lr = 0.02 if finetune else 0.1 * args.batch_size / 512
    if args.backbone_lr_mult is None:
        args.backbone_lr_mult = 0.1 if finetune else 1.0
    if args.freeze_epochs is None:
        args.freeze_epochs = 1 if finetune else 0
    if args.warmup_epochs is None:
        args.warmup_epochs = 0.0 if finetune else 1.0
    print(f"[cfg] device={device} amp={use_amp} " + " ".join(f"{k}={v}" for k, v in vars(args).items()))

    # ---- data
    train_set = FaceTrainSet(args.data, lowq_prob=args.lowq_prob)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=device == "cuda", drop_last=True, persistent_workers=args.workers > 0)
    print(f"[data] total {len(train_set)} images, {train_set.num_classes} identities")

    bin_paths = list(args.val_bins)
    if args.val_dir:
        for n in VAL_NAMES:
            p = os.path.join(args.val_dir, n + ".bin")
            if os.path.isfile(p) and p not in bin_paths:
                bin_paths.append(p)
    val_sets = {}
    for p in bin_paths:
        name = os.path.splitext(os.path.basename(p))[0]
        val_sets[name] = load_bin(p)
        print(f"[val] {name}: {len(val_sets[name][1])} pairs")
    if not val_sets:
        print("[val] WARNING: no validation bins found - best.pt will just be the last epoch")

    # ---- model
    model = build_iresnet(args.arch, dropout=args.dropout).to(device)
    if finetune:
        state = torch.load(args.pretrained, map_location="cpu")
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        state = {k.replace("module.", ""): v.float() for k, v in state.items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[model] loaded pretrained {args.pretrained} (missing={len(missing)}, unexpected={len(unexpected)})")
        if missing:
            print("        missing keys:", missing[:10])
    head = build_head(args.loss, 512, train_set.num_classes).to(device)

    bb_params = [p for n, p in model.named_parameters() if n != "features.weight"]
    opt = torch.optim.SGD([
        {"params": bb_params, "lr_mult": args.backbone_lr_mult},
        {"params": head.parameters(), "lr_mult": 1.0},
    ], lr=args.lr, momentum=0.9, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_epoch = len(loader) if not args.max_steps_per_epoch else min(len(loader), args.max_steps_per_epoch)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)

    start_epoch, step, best_score = 0, 0, -1.0
    last_path = os.path.join(args.out, "last.pt")
    if args.resume and os.path.isfile(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best_score = ck["epoch"] + 1, ck["step"], ck["best_score"]
        print(f"[resume] from epoch {start_epoch}, best so far {best_score:.4f}")

    if val_sets and start_epoch == 0:
        base = evaluate_bins(model, val_sets, device)
        print("[val] before training: " + "  ".join(f"{k}={v['acc']*100:.2f}%" for k, v in base.items()))

    log_path = os.path.join(args.out, "log.csv")
    new_log = not os.path.isfile(log_path) or not args.resume
    logf = open(log_path, "w" if new_log else "a", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["epoch", "loss", "lr"] + [f"{n}_acc" for n in val_sets] + ["mean_acc", "time_s"])

    for epoch in range(start_epoch, args.epochs):
        frozen = epoch < args.freeze_epochs
        set_backbone_trainable(model, not frozen)
        model.train()
        if frozen:
            model.eval()  # keep pretrained BatchNorm statistics while the head warms up
        head.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for it, (x, y) in enumerate(loader):
            if args.max_steps_per_epoch and it >= args.max_steps_per_epoch:
                break
            lr = lr_at(step, total_steps, warmup_steps, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr * g["lr_mult"]
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                if frozen:
                    with torch.no_grad():
                        emb = model(x)
                else:
                    emb = model(x)
            loss = head(emb.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 5.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            run_loss += loss.item()
            n += 1
            if it % 100 == 0:
                print(f"  ep {epoch} it {it}/{steps_per_epoch} loss {loss.item():.3f} lr {lr:.5f}"
                      f"{' (backbone frozen)' if frozen else ''}", flush=True)

        val = evaluate_bins(model, val_sets, device) if val_sets else {}
        mean_acc = float(np.mean([v["acc"] for v in val.values()])) if val else float(epoch)
        thr = float(np.mean([v["thr"] for v in val.values()])) if val else None
        dt = time.time() - t0
        print(f"[epoch {epoch}] loss {run_loss / max(1, n):.4f}  " +
              "  ".join(f"{k}={v['acc']*100:.2f}%" for k, v in val.items()) +
              (f"  mean={mean_acc*100:.2f}%" if val else "  (no validation bins -> accuracy not measured)") +
              f"  ({dt/60:.1f} min)", flush=True)
        logw.writerow([epoch, run_loss / max(1, n), lr] + [v["acc"] for v in val.values()] + [mean_acc, int(dt)])
        logf.flush()

        if mean_acc > best_score:
            best_score = mean_acc
            best_path = os.path.join(args.out, "best.pt")
            save_ckpt(best_path, model, args, thr, val, {"epoch": epoch})
            # fp16 copy for the app: half the size (R50: ~87 MB, fits GitHub's 100 MB limit),
            # the backend converts it back to fp32 on load, accuracy is unchanged.
            save_ckpt(os.path.join(args.out, "arcface_model.pt"), model, args, thr, val, {"epoch": epoch}, half=True)
            print(f"  -> new best, saved {best_path} (threshold {thr})")

        torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step,
                    "best_score": best_score}, last_path)

    logf.close()
    if val_sets:
        print(f"[done] best mean val accuracy {best_score*100:.2f}%  ->  {os.path.join(args.out, 'arcface_model.pt')}")
    else:
        print(f"[done] saved last epoch (no validation bins given)  ->  {os.path.join(args.out, 'arcface_model.pt')}")


if __name__ == "__main__":
    main()
