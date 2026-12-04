"""
Sketch <-> Photo face matching (cross-modal face verification / retrieval)

Commands
  train   Train on real sketch-photo pairs and/or photos (sketches are synthesised on the fly)
  match   Compare ONE sketch with ONE photo -> match percentage
  search  Compare ONE sketch against a FOLDER of photos -> ranked list with percentages

Data
  --data  DIR   real pairs:  DIR/sketches/<id>.jpg  +  DIR/photos/<id>.jpg   (CUFS, CUFSF, IIIT-D...)
  --synth DIR   any folder of face photos (CelebA, FFHQ, LFW...). One photo = one person.
                A pencil sketch is generated randomly (several styles) every time it is loaded.

Examples
  python sketch_face_match.py train --synth celeba/ --data cufs/ --epochs 30
  python sketch_face_match.py match --sketch s.jpg --photo p.jpg
  python sketch_face_match.py search --sketch s.jpg --gallery photos/ --top 5
"""
import argparse, glob, os, random
import cv2
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from facenet_pytorch import InceptionResnetV1
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = DEV == "cuda"
SIZE = 160
IMG_EXT = ("jpg", "jpeg", "png", "bmp", "webp")
norm = T.Normalize([0.5] * 3, [0.5] * 3)
geo = [T.Resize((SIZE, SIZE)), T.RandomHorizontalFlip(),
       T.RandomAffine(8, (0.05, 0.05), (0.95, 1.05))]
tf_photo = T.Compose(geo + [T.ColorJitter(0.3, 0.3), T.ToTensor(), norm])
tf_sketch = T.Compose(geo + [T.ToTensor(), norm])
tf_eval = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), norm])


# ----------------------------------------------------------------- synthetic sketches
def random_sketch(img):
    """Photo (PIL) -> random pencil-style sketch (PIL RGB). Mixes several drawing styles."""
    g8 = np.array(img.convert("L"))
    style = random.choice(["dodge", "dodge", "xdog", "edge"])
    if style == "dodge":                       # classic colour-dodge pencil sketch
        k = random.choice([11, 15, 21, 31]) | 1
        blur = cv2.GaussianBlur(255 - g8, (k, k), 0)
        out = cv2.divide(g8, np.maximum(255 - blur, 1).astype(np.uint8), scale=256).astype(np.float32)
    elif style == "xdog":                      # thick, ink-like lines
        g = g8.astype(np.float32) / 255
        s = random.uniform(0.6, 1.6)
        d = cv2.GaussianBlur(g, (0, 0), s) - 0.98 * cv2.GaussianBlur(g, (0, 0), s * 1.6)
        eps, phi = random.uniform(-0.005, 0.01), random.uniform(50, 150)
        out = np.where(d >= eps, 1.0, 1 + np.tanh(phi * (d - eps))) * 255
    else:                                      # contour drawing
        e = cv2.Canny(g8, random.randint(30, 80), random.randint(100, 180))
        out = 255 - cv2.GaussianBlur(e, (3, 3), 0).astype(np.float32)
    out = np.clip(out, 0, 255) / 255
    out = out ** random.uniform(0.7, 1.6)                       # darkness of strokes
    out = out + np.random.normal(0, random.uniform(0, 0.04), out.shape)  # paper grain
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(out).convert("RGB")


# ----------------------------------------------------------------- data
def list_imgs(root):
    return sorted(p for e in IMG_EXT for p in glob.glob(f"{root}/**/*.{e}", recursive=True))


def load_real(root):
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    sk = {stem(p): p for p in list_imgs(f"{root}/sketches")}
    ph = {stem(p): p for p in list_imgs(f"{root}/photos")}
    return [(ph[k], sk[k]) for k in sorted(set(sk) & set(ph))]


class DS(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        pp, sp = self.items[i]
        p = Image.open(pp).convert("RGB")
        if sp is not None:
            s = Image.open(sp).convert("RGB")
        else:
            if not self.train: random.seed(i)   # deterministic synthetic eval
            s = random_sketch(p)
        return (tf_sketch(s), tf_photo(p)) if self.train else (tf_eval(s), tf_eval(p))


# ----------------------------------------------------------------- model
class Net(nn.Module):
    """Two-branch network. Each branch = Inception-ResNet-v1 pretrained on VGGFace2 -> 512-d unit vector."""
    def __init__(self, pretrained=True):
        super().__init__()
        w = "vggface2" if pretrained else None
        self.sk, self.ph = InceptionResnetV1(pretrained=w), InceptionResnetV1(pretrained=w)
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(20.0))))

    def forward(self, s, p):
        return F.normalize(self.sk(s), dim=1), F.normalize(self.ph(p), dim=1)


def info_nce(zs, zp, scale):
    """Symmetric InfoNCE. Every other person in the batch is a negative, so
    different people are pushed apart (low score) and the same person pulled together."""
    logits = scale * zs @ zp.t()
    y = torch.arange(len(zs), device=zs.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y)) / 2


@torch.no_grad()
def embed_all(model, loader):
    model.eval(); S, P = [], []
    for s, p in loader:
        with torch.autocast(device_type="cuda", enabled=AMP):
            zs, zp = model(s.to(DEV), p.to(DEV))
        S.append(zs.float().cpu()); P.append(zp.float().cpu())
    return torch.cat(S), torch.cat(P)


def pair_scores(S, P):
    sim = (S @ P.t()).numpy(); n = len(sim)
    return sim, np.diag(sim), sim[~np.eye(n, dtype=bool)]


def metrics(S, P):
    sim, g, i = pair_scores(S, P)
    y = np.r_[np.ones_like(g), np.zeros_like(i)]
    fpr, tpr, _ = roc_curve(y, np.r_[g, i])
    out = {"rank1": float((sim.argmax(1) == np.arange(len(sim))).mean()),
           "EER": float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))])}
    for far in (1e-2, 1e-3):
        out[f"TAR@FAR={far}"] = float(tpr[np.searchsorted(fpr, far, side="right") - 1])
    return out


# ----------------------------------------------------------------- train
def train(a):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    real = load_real(a.data) if a.data else []
    synth = [(p, None) for p in list_imgs(a.synth)] if a.synth else []
    random.shuffle(real); random.shuffle(synth)
    if real:   # person-disjoint split: test people never seen in training
        n = len(real); ntr, nva = int(.7 * n), int(.15 * n)
        tr_real, va, te = real[:ntr], real[ntr:ntr + nva], real[ntr + nva:]
    else:
        print("WARNING: no real sketches given; validation/test use SYNTHETIC sketches only,"
              " so reported numbers will be optimistic.")
        tr_real, va, te = [], synth[:300], synth[300:600]; synth = synth[600:]
    tr = tr_real + synth
    print(f"train {len(tr)} ({len(tr_real)} real pairs + {len(synth)} synthetic) | val {len(va)} | test {len(te)}")
    dl = lambda it, t: DataLoader(DS(it, t), batch_size=a.bs if t else 64, shuffle=t,
                                  drop_last=t, num_workers=a.workers, pin_memory=AMP)
    dtr, dva, dte = dl(tr, True), dl(va, False), dl(te, False)

    model = Net().to(DEV)
    if a.init: model.load_state_dict(torch.load(a.init, map_location=DEV)["model"])
    opt = torch.optim.AdamW([{"params": list(model.sk.parameters()) + list(model.ph.parameters()), "lr": a.lr},
                             {"params": [model.log_scale], "lr": 1e-2}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-2], total_steps=a.epochs * len(dtr))
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    best = 9
    for ep in range(a.epochs):
        model.train()
        for s, p in dtr:
            with torch.autocast(device_type="cuda", enabled=AMP):
                zs, zp = model(s.to(DEV), p.to(DEV))
            loss = info_nce(zs.float(), zp.float(), model.log_scale.exp().clamp(max=100))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        m = metrics(*embed_all(model, dva))
        print(f"epoch {ep+1:02d}  loss {loss.item():.3f}  val {m}")
        if m["EER"] <= best:
            best = m["EER"]; torch.save(model.state_dict(), "best.pt")

    model.load_state_dict(torch.load("best.pt", map_location=DEV))
    _, g_va, i_va = pair_scores(*embed_all(model, dva))
    # strict threshold chosen on VALIDATION so that only 0.1% of different-person pairs pass
    thr = float(np.quantile(i_va, 0.999))
    cal = LogisticRegression(class_weight="balanced").fit(
        np.r_[g_va, i_va].reshape(-1, 1), np.r_[np.ones_like(g_va), np.zeros_like(i_va)])
    St, Pt = embed_all(model, dte)
    _, g_te, i_te = pair_scores(St, Pt)
    print("\nTEST on unseen people:", metrics(St, Pt))
    print(f"At strict threshold {thr:.3f}: true-match rate {np.mean(g_te >= thr)*100:.2f}% | "
          f"false-match rate {np.mean(i_te >= thr)*100:.3f}%")
    torch.save({"model": model.state_dict(), "w": float(cal.coef_[0, 0]),
                "b": float(cal.intercept_[0]), "thr": thr}, "final.pt")
    print("Saved final.pt")


# ----------------------------------------------------------------- inference
def load_model():
    ck = torch.load("final.pt", map_location=DEV)
    m = Net(pretrained=False).to(DEV); m.load_state_dict(ck["model"]); m.eval()
    return m, ck


@torch.no_grad()
def embed_img(model, path, branch):
    x = tf_eval(Image.open(path).convert("RGB"))[None].to(DEV)
    net = model.sk if branch == "sk" else model.ph
    z = F.normalize(net(x), dim=1) + F.normalize(net(torch.flip(x, [3])), dim=1)  # flip TTA
    return F.normalize(z, dim=1)


def to_percent(cos, ck):
    pct = 100 / (1 + np.exp(-(ck["w"] * cos + ck["b"])))
    return min(pct, 10.0) if cos < ck["thr"] else pct       # hard gate: below threshold = no match


def match(a):
    model, ck = load_model()
    cos = float((embed_img(model, a.sketch, "sk") * embed_img(model, a.photo, "ph")).sum())
    print(f"cosine={cos:.3f}  match={to_percent(cos, ck):.1f}%  ->",
          "MATCH" if cos >= ck["thr"] else "NO MATCH")


def search(a):
    model, ck = load_model()
    zs = embed_img(model, a.sketch, "sk")
    res = sorted(((float((zs * embed_img(model, p, "ph")).sum()), p) for p in list_imgs(a.gallery)), reverse=True)
    for rank, (cos, p) in enumerate(res[:a.top], 1):
        print(f"{rank:>2}. {to_percent(cos, ck):5.1f}%  cos={cos:.3f}  {'MATCH' if cos >= ck['thr'] else 'no match'}  {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--data"); t.add_argument("--synth")
    t.add_argument("--epochs", type=int, default=30); t.add_argument("--bs", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--workers", type=int, default=4)
    t.add_argument("--init", help="final.pt to continue/fine-tune from")
    m = sp.add_parser("match"); m.add_argument("--sketch", required=True); m.add_argument("--photo", required=True)
    s = sp.add_parser("search"); s.add_argument("--sketch", required=True)
    s.add_argument("--gallery", required=True); s.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "train":
        assert a.data or a.synth, "give --data and/or --synth"
    {"train": train, "match": match, "search": search}[a.cmd](a)
