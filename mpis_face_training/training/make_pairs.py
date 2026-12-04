"""Build a labelled test-pair list with the hard positive AND negative cases MPIS cares about.

Step 1 - index a dataset into metadata (path, identity, age, gender):
  python training/make_pairs.py index fgnet   data/raw/fgnet/images   data/meta_fgnet.csv
  python training/make_pairs.py index utkface data/raw/UTKFace        data/meta_utk.csv
  python training/make_pairs.py index cacd    data/raw/CACD2000       data/meta_cacd.csv
  python training/make_pairs.py index folder  data/raw/my_indian_set  data/meta_mine.csv   # <person>/<img>

Step 2 - sample pairs per group:
  python training/make_pairs.py pairs data/meta_fgnet.csv data/meta_utk.csv data/meta_cacd.csv \
         --out data/test_pairs.csv --per-group 1000

Groups produced (pairs are only formed WITHIN one dataset, so the model can't cheat
by spotting the photo style of a dataset):
  genuine  (same person, system SHOULD match)
    G_same_age      age gap <= 5 years
    G_cross_age     age gap >= 10 years
    G_child_adult   one photo < 13 yrs, other >= 18 yrs      <- missing-child scenario (FG-NET, CACD)
    G_same_person   ages unknown (index kind "folder")
  impostor (different people, system must NOT match)
    I_cross_gender  male vs female                            (needs gender: UTKFace)
    I_child_adult   child vs adult
    I_hard          same gender, age gap <= 5                 <- the realistic false-alarm case
    I_random        any two different people
Note: UTKFace has no identity labels; each image is treated as a different person, so it only
contributes impostor pairs.
"""
import argparse
import csv
import os
import random
import re
from collections import defaultdict

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CHILD, ADULT = 13, 18


def _walk(root):
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            if fn.lower().endswith(IMG_EXT):
                yield os.path.join(dp, fn)


def index_fgnet(root):
    # 001A02.JPG, 001A43a.JPG -> subject 001, age 2 / 43
    for p in _walk(root):
        m = re.match(r"(\d+)A(\d+)", os.path.basename(p), re.I)
        if m:
            yield p, "fgnet_" + m.group(1), int(m.group(2)), ""


def index_utkface(root):
    # [age]_[gender]_[race]_[datetime].jpg  gender: 0 male, 1 female
    for p in _walk(root):
        parts = os.path.basename(p).split("_")
        if len(parts) >= 3 and parts[0].isdigit() and parts[1] in ("0", "1"):
            yield p, "utk_" + os.path.basename(p), int(parts[0]), "M" if parts[1] == "0" else "F"


def index_cacd(root):
    # 23_Name_Surname_0001.jpg
    for p in _walk(root):
        parts = os.path.splitext(os.path.basename(p))[0].split("_")
        if len(parts) >= 3 and parts[0].isdigit():
            yield p, "cacd_" + "_".join(parts[1:-1]), int(parts[0]), ""


def index_folder(root):
    for p in _walk(root):
        yield p, "dir_" + os.path.basename(os.path.dirname(p)), "", ""


INDEXERS = {"fgnet": index_fgnet, "utkface": index_utkface, "cacd": index_cacd, "folder": index_folder}


def cmd_index(a):
    rows = list(INDEXERS[a.kind](a.root))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "identity", "age", "gender", "source"])
        for p, i, age, g in rows:
            w.writerow([os.path.abspath(p), i, age, g, a.kind])
    print(f"indexed {len(rows)} images, {len(set(r[1] for r in rows))} identities -> {a.out}")


def _num(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def load_meta(paths):
    rows = []
    for mp in paths:
        with open(mp) as f:
            for r in csv.DictReader(f):
                r["age"] = _num(r.get("age"))
                r["gender"] = (r.get("gender") or "").strip().upper()[:1]
                r["source"] = r.get("source") or os.path.basename(mp)
                rows.append(r)
    return rows


def is_child(a):
    return a is not None and a < CHILD


def is_adult(a):
    return a is not None and a >= ADULT


def group_of(x, y):
    same = x["identity"] == y["identity"]
    ax, ay = x["age"], y["age"]
    gap = abs(ax - ay) if ax is not None and ay is not None else None
    child_adult = (is_child(ax) and is_adult(ay)) or (is_child(ay) and is_adult(ax))
    groups = []
    if same:
        if gap is not None and gap <= 5:
            groups.append("G_same_age")
        if gap is not None and gap >= 10:
            groups.append("G_cross_age")
        if child_adult:
            groups.append("G_child_adult")
        if gap is None:
            groups.append("G_same_person")  # age unknown (e.g. your own folder of people)
    else:
        gx, gy = x["gender"], y["gender"]
        if gx and gy and gx != gy:
            groups.append("I_cross_gender")
        if child_adult:
            groups.append("I_child_adult")
        if gx and gy and gx == gy and gap is not None and gap <= 5:
            groups.append("I_hard")
        groups.append("I_random")
    return groups


def cmd_pairs(a):
    rng = random.Random(a.seed)
    rows = load_meta(a.meta)
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)

    buckets = defaultdict(set)
    target = a.per_group
    for src, items in by_src.items():
        by_id = defaultdict(list)
        for r in items:
            by_id[r["identity"]].append(r)
        # genuine: all within-identity pairs for small identities, a random sample for big ones
        for ident, imgs in by_id.items():
            k = len(imgs)
            if k < 2:
                continue
            if k <= 25:
                idx_pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
            else:
                idx_pairs = {tuple(sorted(rng.sample(range(k), 2))) for _ in range(300)}
            for i, j in idx_pairs:
                for g in group_of(imgs[i], imgs[j]):
                    buckets[g].add((imgs[i]["path"], imgs[j]["path"], 1))
        # impostor: random sampling
        n = len(items)
        if n < 2:
            continue
        for _ in range(target * 40):
            x, y = items[rng.randrange(n)], items[rng.randrange(n)]
            if x["identity"] == y["identity"]:
                continue
            for g in group_of(x, y):
                buckets[g].add((x["path"], y["path"], 0))

    out_rows = []
    for g in sorted(buckets):
        pairs = sorted(buckets[g])
        rng.shuffle(pairs)
        for p1, p2, same in pairs[:target]:
            out_rows.append((p1, p2, same, g))
        print(f"{g:16s} {min(len(pairs), target):6d} pairs (available {len(pairs)})")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path1", "path2", "same", "group"])
        w.writerows(out_rows)
    print(f"wrote {len(out_rows)} pairs -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("kind", choices=sorted(INDEXERS))
    i.add_argument("root")
    i.add_argument("out")
    p = sub.add_parser("pairs")
    p.add_argument("meta", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--per-group", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cmd_index(a) if a.cmd == "index" else cmd_pairs(a)


if __name__ == "__main__":
    main()
