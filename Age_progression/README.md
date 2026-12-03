# UTKFace Age Progression Training Suite

Training workspace for **UTKFace** age progression across three GAN architectures:
1. **Re-Aging GAN (RAGAN)** (`models/ragan/`) — Encoder–decoder with personalized age-modulated residual blocks (AdaIN/FiLM), projection age discriminator, cycle consistency, and VGG perceptual identity loss.
2. **IPCGAN** (`models/ipcgan/`) — Identity-Preserved Conditional GAN with spatial age one-hot conditioning, conditional LSGAN PatchGAN discriminator, pretrained/co-trained age-group classifier, and perceptual identity loss.
3. **StyleGAN2-ADA** (`models/stylegan2_ada/`) — Pure-PyTorch StyleGAN2 with Adaptive Discriminator Augmentation (ADA), lazy R1 regularization, and EMA generator, plus a launcher (`run_official_nvlabs.py`) for `NVlabs/stylegan2-ada-pytorch`.

---

## 1. Environment Setup (GPU recommended)

Install PyTorch with CUDA support (for NVIDIA GPUs) and the remaining dependencies:
```bash
pip install -r requirements.txt
```
> **Note:** On a CPU-only machine, full GAN training on 20k+ faces will be prohibitively slow; use `--smoke-test` locally to verify code paths and run full training on a CUDA GPU (local GPU, Colab, or Kaggle).

---

## 2. Prepare the UTKFace Dataset

1. Download **Aligned&Cropped Faces** from Hugging Face (`py97/UTKFace-Cropped`) into `data/utkface_raw/`:
   ```bash
   winget install git-xet

   git clone git@hf.co:datasets/py97/UTKFace-Cropped data/utkface_raw

   # If you want to clone without large files - just their pointers
   GIT_LFS_SKIP_SMUDGE=1 git clone git@hf.co:datasets/py97/UTKFace-Cropped data/utkface_raw
   ```
   Or let `scripts/prepare_utkface.py` run the download (with automatic HTTPS fallback if SSH keys are not configured) and extract `UTKFace.tar.gz` by passing `--download`.
2. Build the train/val manifest (`data/processed/metadata.csv`) and optional StyleGAN2-ADA image export:
   ```bash
   python scripts/prepare_utkface.py --raw-dir data/utkface_raw --out-csv data/processed/metadata.csv --export-stylegan-dir data/stylegan2_utkface --stylegan-size 128
   ```
   Standard age groups assigned automatically:
   - `0`: `0-19`
   - `1`: `20-29`
   - `2`: `30-39`
   - `3`: `40-49`
   - `4`: `50+`

---

## 3. Train the Models

### Quick Smoke Test (CPU/GPU, synthetic data)
Verify all three pipelines end-to-end:
```bash
python scripts/train_all.py --smoke-test --models ragan ipcgan stylegan2_ada
```

### Full Training (after preparing `data/processed/metadata.csv`)
Train all three sequentially:
```bash
python scripts/train_all.py --data-path data/processed/metadata.csv --image-size 128 --batch-size 16 --epochs 50
```

Or run individually:
```bash
# 1. Re-Aging GAN (RAGAN)
python models/ragan/train.py --data-path data/processed/metadata.csv --image-size 128 --batch-size 16 --epochs 50

# 2. IPCGAN
python models/ipcgan/train.py --data-path data/processed/metadata.csv --image-size 128 --batch-size 16 --epochs 50

# 3. StyleGAN2-ADA (standalone PyTorch)
python models/stylegan2_ada/train.py --data-path data/processed/metadata.csv --image-size 128 --batch-size 16 --epochs 80

# 3b. StyleGAN2-ADA (official NVlabs CUDA repo)
python models/stylegan2_ada/run_official_nvlabs.py --source-dir data/stylegan2_utkface --cond --gpus 1 --kimg 2000
```

Outputs (sample grids and `.pt` checkpoints) are written to `outputs/<model_name>/`.

---

## 4. Run Inference

Generate age-progression outputs using the pretrained high-resolution **HRFAE** model (default, `1024x1024` with residual blending, eye-based FFHQ alignment, LAB color preservation, temple graying, test-time averaging, and seamless paste-back onto the original photo) or your locally trained UTKFace models (`ragan`, `ipcgan`, `stylegan2_ada`):
```bash
# High-resolution age progression across ages 25, 35, 45, 55, 65 on an uploaded photo
python scripts/infer.py --image upload/face.jpeg

# Specify an exact target age (e.g., 55 or 65), or pass --prompt-age to enter it interactively
python scripts/infer.py --image upload/face.jpeg --target-age 55 --tta 4
python scripts/infer.py --image upload/face.jpeg --prompt-age

# Optional knobs: estimated input age, residual strength, or save aligned 1024x1024 crop only
python scripts/infer.py --image upload/face.jpeg --target-age 65 --est-age 22 --alpha 1.35 --no-paste-back

# Run inference across all available models on validation samples
python scripts/infer.py --model all
```
Inference outputs are saved under `outputs/<model_name>/inference/` (`age_progression.png` for multi-age grids, or `age_<N>.png` and `comparison_age_<N>.png` when a target age is entered).
