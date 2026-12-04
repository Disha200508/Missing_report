"""Detect + align raw photos into 112x112 ArcFace crops (same alignment the app uses).

Input layout : raw_root/<person_id>/*.jpg   (any size, any pose)
Output layout: out_root/<person_id>/*.jpg   (112x112 aligned) -> usable by train.py and evaluate.py

Examples:
  python training/prepare_data.py data/raw/imfdb data/aligned/imfdb
  python training/prepare_data.py data/raw/fgnet  data/aligned/fgnet --flat   # files not in sub-folders

Identities with fewer than --min-images aligned photos are dropped (they can't teach the
model anything about "same person").
"""
import argparse
import os
import sys

import cv2
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))
from face_align import FaceAligner  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--flat", action="store_true", help="src has images directly (no person sub-folders)")
    p.add_argument("--min-images", type=int, default=2)
    p.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    a = p.parse_args()

    aligner = FaceAligner(device=a.device)
    jobs = []
    if a.flat:
        for fn in sorted(os.listdir(a.src)):
            if fn.lower().endswith(IMG_EXT):
                jobs.append((os.path.join(a.src, fn), os.path.join(a.dst, fn)))
    else:
        for pid in sorted(os.listdir(a.src)):
            d = os.path.join(a.src, pid)
            if not os.path.isdir(d):
                continue
            imgs = [f for f in sorted(os.listdir(d)) if f.lower().endswith(IMG_EXT)]
            for fn in imgs:
                jobs.append((os.path.join(d, fn), os.path.join(a.dst, pid, fn)))

    ok = fail = 0
    for src, dst in tqdm(jobs, desc="aligning"):
        dst = os.path.splitext(dst)[0] + ".jpg"
        if os.path.isfile(dst):
            ok += 1
            continue
        try:
            face = aligner.align(src)
        except Exception:
            face = None
        if face is None:
            fail += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cv2.imwrite(dst, cv2.cvtColor(face, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        ok += 1

    dropped = 0
    if not a.flat and a.min_images > 1 and os.path.isdir(a.dst):
        for pid in os.listdir(a.dst):
            d = os.path.join(a.dst, pid)
            if os.path.isdir(d) and len(os.listdir(d)) < a.min_images:
                for f in os.listdir(d):
                    os.remove(os.path.join(d, f))
                os.rmdir(d)
                dropped += 1
    print(f"aligned {ok}, no face found {fail}, identities dropped (<{a.min_images} imgs) {dropped}")


if __name__ == "__main__":
    main()
