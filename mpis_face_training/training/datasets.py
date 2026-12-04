"""Training / validation data readers.

Supported training sources (can be mixed in one run):
  * InsightFace RecordIO  : a folder containing train.rec + train.idx
                            (faces_webface_112x112 = CASIA-WebFace, ms1m-retinaface, glint360k ...)
                            Read directly, no mxnet needed.
  * Aligned image folder  : root/<person_id>/*.jpg, already 112x112 (output of prepare_data.py)

Validation: InsightFace .bin pair files (lfw.bin, cfp_fp.bin, agedb_30.bin, calfw.bin, cplfw.bin),
which ship inside the same InsightFace dataset folders.
"""
import os
import io
import pickle
import struct

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
_REC_MAGIC = 0xCED7230A


# ---------------------------------------------------------------- RecordIO (no mxnet)
class RecordIO:
    def __init__(self, rec_path, idx_path):
        self.rec_path = rec_path
        self.offsets = {}
        with open(idx_path) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    self.offsets[int(parts[0])] = int(parts[1])
        self._f = None
        self._pid = None

    def _file(self):
        # One handle per process: forked DataLoader workers must NOT share the parent's
        # handle (they would share its seek position and read garbage).
        if self._f is None or self._pid != os.getpid():
            self._f = open(self.rec_path, "rb")
            self._pid = os.getpid()
        return self._f

    def read(self, key):
        f = self._file()
        f.seek(self.offsets[key])
        magic, lrec = struct.unpack("II", f.read(8))
        if magic != _REC_MAGIC:
            raise IOError(f"bad RecordIO magic at key {key}")
        length = lrec & ((1 << 29) - 1)
        return f.read(length)

    def read_header(self, key):
        f = self._file()
        f.seek(self.offsets[key] + 8)
        return unpack_header(f.read(24 + 4 * 4))

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_f"] = None
        return d


def unpack_header(buf):
    flag, label, id1, id2 = struct.unpack("IfQQ", buf[:24])
    if flag > 0:
        label = np.frombuffer(buf[24:24 + 4 * flag], dtype=np.float32)
    return flag, label


def unpack_record(buf):
    flag, label = unpack_header(buf)
    start = 24 + 4 * flag if flag > 0 else 24
    return label, buf[start:]


def decode_rgb(img_bytes):
    arr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


class RecordSource:
    """List of (record key, label) for one InsightFace .rec dataset."""

    def __init__(self, folder):
        self.rec = RecordIO(os.path.join(folder, "train.rec"), os.path.join(folder, "train.idx"))
        cache = os.path.join(folder, "labels_cache.npy")
        flag, lab = self.rec.read_header(0)
        if flag > 0:
            keys = list(range(1, int(lab[0])))
        else:
            keys = sorted(self.rec.offsets)
        if os.path.isfile(cache):
            arr = np.load(cache)
        else:
            print(f"[data] scanning labels of {len(keys)} records in {folder} (one-time)...")
            labels = []
            for k in keys:
                _, l = self.rec.read_header(k)
                labels.append(int(l if np.isscalar(l) else l[0]))
            arr = np.stack([np.array(keys), np.array(labels)], 1).astype(np.int64)
            try:
                np.save(cache, arr)
            except OSError:
                pass  # read-only input folder (e.g. Kaggle /kaggle/input)
        self.keys = arr[:, 0]
        self.labels = arr[:, 1]

    def load(self, i):
        label, img = unpack_record(self.rec.read(int(self.keys[i])))
        return decode_rgb(img)


class FolderSource:
    """root/<identity>/<image>; images should already be aligned 112x112."""

    def __init__(self, root):
        ids = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        paths, labels = [], []
        for li, d in enumerate(ids):
            for fn in sorted(os.listdir(os.path.join(root, d))):
                if fn.lower().endswith(IMG_EXT):
                    paths.append(os.path.join(root, d, fn))
                    labels.append(li)
        self.paths = paths
        self.labels = np.array(labels, dtype=np.int64)

    def load(self, i):
        return np.asarray(Image.open(self.paths[i]).convert("RGB"))


def open_source(path):
    if os.path.isfile(os.path.join(path, "train.rec")):
        return RecordSource(path)
    return FolderSource(path)


# ---------------------------------------------------------------- augmentation
def low_quality(img, rng):
    """Simulate CCTV / WhatsApp-forwarded photos: downscale, blur, JPEG artefacts."""
    h, w = img.shape[:2]
    s = rng.uniform(0.2, 0.7)
    small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.5:
        q = int(rng.integers(20, 60))
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return img


def to_tensor(img_rgb):
    """uint8 HxWx3 RGB -> float CHW in [-1, 1] (ArcFace normalisation)."""
    if img_rgb.shape[:2] != (112, 112):
        img_rgb = cv2.resize(img_rgb, (112, 112), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(np.array(img_rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1).float()
    return (t / 255.0 - 0.5) / 0.5


class FaceTrainSet(Dataset):
    """Concatenation of several sources; labels are offset so identities never collide."""

    def __init__(self, paths, lowq_prob=0.2, gray_prob=0.05, train=True):
        self.sources, self.index, all_labels = [], [], []
        offset = 0
        for p in paths:
            src = open_source(p)
            n_cls = int(src.labels.max()) + 1
            self.sources.append(src)
            for i in range(len(src.labels)):
                self.index.append((len(self.sources) - 1, i))
            all_labels.append(src.labels + offset)
            print(f"[data] {p}: {len(src.labels)} images, {n_cls} identities")
            offset += n_cls
        self.labels = np.concatenate(all_labels)
        self.num_classes = offset
        self.lowq_prob, self.gray_prob, self.train = lowq_prob, gray_prob, train
        self._rng = None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if self._rng is None:
            self._rng = np.random.default_rng((os.getpid() * 7919 + i) % (2**32))
        rng = self._rng
        s, j = self.index[i]
        img = self.sources[s].load(j)
        if self.train:
            if rng.random() < 0.5:
                img = img[:, ::-1]
            if self.lowq_prob > 0 and rng.random() < self.lowq_prob:
                img = low_quality(np.ascontiguousarray(img), rng)
            if self.gray_prob > 0 and rng.random() < self.gray_prob:
                g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY)
                img = np.stack([g, g, g], -1)
        return to_tensor(img), int(self.labels[i])


# ---------------------------------------------------------------- validation .bin
def load_bin(path):
    """InsightFace verification bin -> (N*2 tensor images, issame bool array)."""
    with open(path, "rb") as f:
        bins, issame = pickle.load(f, encoding="bytes")
    imgs = []
    for b in bins:
        if isinstance(b, np.ndarray):
            b = b.tobytes()
        imgs.append(to_tensor(decode_rgb(b)))
    return torch.stack(imgs), np.array(issame, dtype=bool)
