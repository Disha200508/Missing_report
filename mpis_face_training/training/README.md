# MPIS face-match model: training guide

## 1. Why the old model did not work

`face_model.pt` (ResNet-18) has **collapsed**: it maps almost every image to nearly the same vector.

* Its matching threshold had to be set to **0.055** cosine distance. A healthy face model separates
  different people by roughly 0.6–1.0.
* Test on totally different inputs (random noise, a black image, gradients): their embeddings were only
  **0.004–0.37** apart (mean 0.11). Two real faces end up even closer.
* The app had already been switched to the pretrained FaceNet fallback because of this.

Typical causes: training with triplet/contrastive loss on a small dataset, no face alignment, too few
identities. The new pipeline fixes all three.

## 2. New pipeline

| Part | Old | New |
|---|---|---|
| Detection | MTCNN, 160×160 box crop | MTCNN + **5-point alignment** to the ArcFace 112×112 template, EXIF rotation fixed, padded retry for tight crops |
| Backbone | ResNet-18 (ImageNet design) | **IResNet-50** (or r18/r34), the InsightFace face backbone |
| Loss | (collapsed) | **ArcFace** margin softmax (or **AdaFace** for low-quality images) |
| Start point | scratch | official **pretrained ArcFace** weights, then fine-tuned on your data |
| Test-time | single image | image + mirror (flip TTA) |
| Threshold | guessed | picked from your own test pairs at a target false-match rate |
| Evaluation | none | per group: cross-gender, child-vs-adult, hard impostors, cross-age |

Files:
```
backend/face_align.py   alignment (shared by training AND the app; must be identical)
backend/iresnet.py      backbone
backend/face_engine.py  + "arcface" backbone (auto-used when arcface_model.pt exists)
backend/reembed.py      re-embed all stored cases/sightings after switching model
training/train.py       training / fine-tuning
training/prepare_data.py  align raw photos -> 112x112 crops
training/make_pairs.py  build test pairs incl. negatives (male/female, child/adult, ...)
training/evaluate.py    before/after report, per-group rates, recommended threshold
```

## 3. Data

**Rule: never test on people you trained on.** Split by dataset (or by identity).

| Dataset | Use | Why |
|---|---|---|
| CASIA-WebFace, InsightFace format `faces_webface_112x112` (has `train.rec`, `train.idx`, `lfw.bin`, `cfp_fp.bin`, `agedb_30.bin`) | train + validation bins | already aligned, ~10k people |
| CACD2000 | train (cross-age) | same celebrities over 10 years |
| IMFDB (Indian Movie Face Database) | train (Indian faces) | the app's real users are Indian |
| **FG-NET** | **test only** | same person from childhood to adult: the missing-child case |
| **UTKFace** | **test only** (impostors) | age + gender labels → male-vs-female and child-vs-adult negatives |
| CALFW / CPLFW `.bin` | validation | cross-age / cross-pose |

Pretrained weights: InsightFace GitHub → `recognition/arcface_torch` → *Model Zoo* →
`ms1mv3_arcface_r50_fp16` → `backbone.pth` (also r18/r34). These are for non-commercial research use,
which is fine for a college project.

Mirrors of most of these are on Kaggle (search the names above). MORPH / IJB-C need an academic request.

## 4. Training on Kaggle (free GPU)

Settings → Accelerator **GPU T4 x2 or P100**, Internet **On**. Add the datasets with *Add Input*.

```bash
# cell 1: code + deps
!git clone https://github.com/Disha200508/Missing_report.git
%cd Missing_report
!pip install -q --no-deps facenet-pytorch==2.6.0
!pip install -q opencv-python-headless tqdm

# cell 2: align extra raw datasets (identity sub-folders). Skip if you only use CASIA.
!python training/prepare_data.py /kaggle/input/imfdb/images  /kaggle/working/aligned/imfdb
!python training/prepare_data.py /kaggle/input/cacd2000-by-person /kaggle/working/aligned/cacd
#   (CACD files are flat "23_Name_Surname_0001.jpg": first sort them into Name_Surname/ folders)

# cell 3: fine-tune pretrained R50 (RECOMMENDED; about 1 h per epoch on CASIA on a T4)
!python training/train.py \
    --data /kaggle/input/faces-webface-112x112 /kaggle/working/aligned/imfdb /kaggle/working/aligned/cacd \
    --pretrained /kaggle/input/arcface-r50/backbone.pth --arch r50 \
    --val-dir /kaggle/input/faces-webface-112x112 \
    --epochs 6 --batch-size 128 --workers 4 --out /kaggle/working/runs/r50_ft

# Kaggle stops after 12 h: add --resume and rerun the same command to continue.
# Low-quality CCTV-style sightings: add --loss adaface (and keep --lowq-prob 0.2 or higher).
# No pretrained file? Drop --pretrained and use --epochs 20 (trains from scratch, slower and weaker).
```

The log prints LFW / CFP-FP / AgeDB accuracy **before** training (pretrained) and after each epoch.
Fine-tuning should hold those numbers (± a little) while improving on your own domain test (step 5).
If they drop by more than ~1%, lower `--lr` (e.g. 0.005) or `--epochs`.

Output: `runs/r50_ft/arcface_model.pt` (fp16, ~87 MB; what the app loads) and `best.pt` (fp32).

## 5. Evaluation with negatives (put these numbers in the report)

```bash
python training/make_pairs.py index fgnet   /kaggle/input/fgnet/images   meta_fgnet.csv
python training/make_pairs.py index utkface /kaggle/input/utkface/UTKFace meta_utk.csv
python training/make_pairs.py pairs meta_fgnet.csv meta_utk.csv --out test_pairs.csv --per-group 1000

python training/evaluate.py test_pairs.csv --backbones custom facenet arcface \
       --model /kaggle/working/runs/r50_ft/arcface_model.pt --fmr 0.01 --out results
```

You get a table like this (old ResNet-18 vs FaceNet vs new model):

```
group            meaning                       custom   facenet   arcface
G_child_adult    match rate (want HIGH)          ...      ...       ...
G_cross_age      match rate (want HIGH)
G_same_age       match rate (want HIGH)
I_child_adult    false-match rate (want ~0)
I_cross_gender   false-match rate (want ~0)
I_hard           false-match rate (want ~0)    <- same gender & age, the realistic false alarm
I_random         false-match rate (want ~0)
```

plus `results/dist_*.png` (distance histograms per group) and a recommended `FACE_THRESHOLD`.
Child→adult will stay the hardest row for any model; that is where your friend's age-progression
model helps (age the child photo first, then match).

## 6. Put it in the app

1. Copy `arcface_model.pt` to the repo root (next to `face_model.pt`). The Dockerfile copies every `*.pt`.
2. On Render set `FACE_THRESHOLD` to the value `evaluate.py` recommended (or leave it unset to use the
   validation threshold stored in the checkpoint). `FACE_BACKBONE` can stay unset: it auto-picks arcface.
3. Deploy, then **once** run `cd backend && python reembed.py` (Render shell, or locally with the same
   `MONGO_URI`). Old embeddings are from a different model and cannot be compared with new ones.

**Render free tier (512 MB RAM):** IResNet-50 needs about 200 MB more RAM than the current FaceNet.
IResNet-18 needs about the same as FaceNet. If the R50 service runs out of memory, train with
`--arch r18 --pretrained <ms1mv3_arcface_r18 backbone.pth>`. It is a little less accurate on side and
cross-age faces, but it is still far better than the collapsed model. Report the R50 numbers too.
