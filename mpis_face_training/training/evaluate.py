"""Evaluate the FULL app pipeline (detection + alignment + embedding + threshold) on labelled pairs,
broken down by group (cross-gender, child-vs-adult, hard impostors, cross-age genuine ...).

  python training/evaluate.py data/test_pairs.csv --backbones arcface facenet custom \
         --model runs/r50_ft/arcface_model.pt --fmr 0.01 --out results/

Prints a before/after table you can paste in the report, picks a threshold for a target
false-match rate, and saves results.json + distance histograms (results/*.png).

Why a target FMR and not "best accuracy": in MPIS almost every comparison is between two
DIFFERENT people (1 new sighting vs thousands of cases). A threshold tuned on balanced
50/50 pairs lets through far too many false alarms for the admin queue.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
from metrics import kfold_accuracy, tar_at_fmr, threshold_at_fmr  # noqa: E402

GENUINE_LABEL = "match rate (want HIGH)"
IMPOSTOR_LABEL = "false-match rate (want ~0)"


def load_pairs(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((r["path1"], r["path2"], int(r["same"]), r.get("group") or ("genuine" if int(r["same"]) else "impostor")))
    return rows


def make_engine(backbone, model_path):
    os.environ["FACE_BACKBONE"] = backbone
    os.environ.pop("FACE_THRESHOLD", None)
    if model_path:
        os.environ["FACE_MODEL_PATH"] = os.path.abspath(model_path)
    import importlib
    import face_engine
    importlib.reload(face_engine)
    return face_engine.FaceEngine(), face_engine.NoFaceError


def run(backbone, model_path, pairs, fmr):
    from tqdm import tqdm

    eng, NoFace = make_engine(backbone, model_path)
    cache, noface = {}, set()
    paths = sorted({p for a, b, _, _ in pairs for p in (a, b)})
    for p in tqdm(paths, desc=f"embedding [{backbone}]"):
        try:
            cache[p] = eng.embed(p)
        except NoFace:
            noface.add(p)
        except Exception as e:  # unreadable file etc.
            print(f"  skip {p}: {e}")
            noface.add(p)

    kept = [(a, b, s, g) for a, b, s, g in pairs if a in cache and b in cache]
    dist = np.array([eng.distance(cache[a], cache[b]) for a, b, _, _ in kept])
    same = np.array([s == 1 for _, _, s, _ in kept])
    groups = np.array([g for _, _, _, g in kept])

    acc, std, best_thr = kfold_accuracy(dist, same)
    rec_thr = threshold_at_fmr(dist, same, fmr)
    tar, _ = tar_at_fmr(dist, same, fmr)
    tar01, _ = tar_at_fmr(dist, same, fmr / 10)

    def per_group(thr):
        out = {}
        for g in sorted(set(groups)):
            m = groups == g
            gen = bool(same[m][0])
            rate = float((dist[m] < thr).mean())
            out[g] = {"n": int(m.sum()), "genuine": gen, "rate": rate,
                      "mean_dist": float(dist[m].mean())}
        return out

    return {
        "backbone": backbone,
        "app_threshold": float(eng.threshold),
        "pairs_used": int(len(kept)),
        "pairs_dropped_no_face": int(len(pairs) - len(kept)),
        "images_no_face": len(noface),
        "kfold_accuracy": acc,
        "kfold_std": std,
        "best_acc_threshold": best_thr,
        f"threshold_at_fmr_{fmr}": rec_thr,
        f"tar_at_fmr_{fmr}": tar,
        f"tar_at_fmr_{fmr/10}": tar01,
        "groups_at_app_threshold": per_group(eng.threshold),
        "groups_at_recommended_threshold": per_group(rec_thr) if rec_thr is not None else {},
        "_dist": dist.tolist(), "_same": same.tolist(), "_groups": groups.tolist(),
    }


def print_report(results, fmr):
    print("\n================ OVERALL ================")
    print(f"{'backbone':10s} {'acc(10-fold)':>13s} {'TAR@FMR'+str(fmr):>14s} {'TAR@FMR'+str(fmr/10):>15s}"
          f" {'rec.thr':>8s} {'app thr':>8s} {'no-face imgs':>13s}")
    for r in results:
        t1 = r[f"tar_at_fmr_{fmr}"]
        t2 = r[f"tar_at_fmr_{fmr/10}"]
        rt = r[f"threshold_at_fmr_{fmr}"]
        print(f"{r['backbone']:10s} {r['kfold_accuracy']*100:12.2f}% {(t1 or 0)*100:13.2f}% {(t2 or 0)*100:14.2f}%"
              f" {rt if rt is not None else float('nan'):8.3f} {r['app_threshold']:8.3f} {r['images_no_face']:13d}")

    for key, title in (("groups_at_recommended_threshold", f"PER GROUP at threshold for FMR={fmr}"),
                       ("groups_at_app_threshold", "PER GROUP at the threshold the app uses today")):
        print(f"\n================ {title} ================")
        gnames = sorted({g for r in results for g in r[key]})
        print(f"{'group':16s} {'meaning':28s} " + " ".join(f"{r['backbone']:>10s}" for r in results))
        for g in gnames:
            gen = next(r[key][g]["genuine"] for r in results if g in r[key])
            cells = []
            for r in results:
                v = r[key].get(g)
                cells.append(f"{v['rate']*100:9.1f}%" if v else f"{'-':>10s}")
            print(f"{g:16s} {GENUINE_LABEL if gen else IMPOSTOR_LABEL:28s} " + " ".join(cells))


def plot(results, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed - skipping plots)")
        return
    for r in results:
        dist, groups = np.array(r["_dist"]), np.array(r["_groups"])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for g in sorted(set(groups)):
            ax.hist(dist[groups == g], bins=60, alpha=0.45, label=g, density=True)
        ax.axvline(r["app_threshold"], color="k", ls="--", lw=1, label=f"app threshold {r['app_threshold']:.2f}")
        ax.set_xlabel("cosine distance (lower = more similar)")
        ax.set_ylabel("density")
        ax.set_title(f"Distance distribution per group - {r['backbone']}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(out_dir, f"dist_{r['backbone']}.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        print(f"saved {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("--backbones", nargs="+", default=["arcface"], choices=["arcface", "facenet", "custom"])
    ap.add_argument("--model", default=None, help="arcface_model.pt to evaluate (default: the one the app finds)")
    ap.add_argument("--fmr", type=float, default=0.01, help="target false-match rate for the recommended threshold")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    pairs = load_pairs(a.pairs)
    print(f"{len(pairs)} pairs, groups: " + ", ".join(f"{g}={sum(1 for p in pairs if p[3]==g)}" for g in sorted({p[3] for p in pairs})))
    results = [run(b, a.model, pairs, a.fmr) for b in a.backbones]
    print_report(results, a.fmr)
    os.makedirs(a.out, exist_ok=True)
    plot(results, a.out)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump([{k: v for k, v in r.items() if not k.startswith("_")} for r in results], f, indent=2)
    print(f"\nsaved {os.path.join(a.out, 'results.json')}")
    for r in results:
        rt = r[f"threshold_at_fmr_{a.fmr}"]
        if rt is not None:
            print(f"-> for {r['backbone']}: set FACE_THRESHOLD={rt:.3f} to get ~{a.fmr*100:g}% false matches "
                  f"(today the app uses {r['app_threshold']:.3f})")


if __name__ == "__main__":
    main()
