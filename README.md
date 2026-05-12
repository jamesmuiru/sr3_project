# SR3 Satellite Super-Resolution — KENET HPC Deployment Guide

**Paper:** Wang et al. (2026) — Cross-platform super-resolution: A diffusion model approach  
**Task:** PlanetScope (3m LR) → NAIP (60cm HR) — 5× spatial enhancement  
**Hardware target:** KENET HPC — 2× NVIDIA L40 (48 GB each), 96 cores, 355 GB RAM per node

---

## Project structure

```
sr3_project/
├── dataset.py          # Dataset classes (importable — fixes HPC multiprocessing)
├── model.py            # SR3 UNet + diffusion model
├── train.py            # Full DDP training script (all 9 model variants)
├── evaluate.py         # PSNR/SSIM/NDVI metrics + plots
├── inference.py        # Full-image SR on a new Planet GeoTIFF
├── train.slurm         # Main 72-hour dual-GPU job
├── debug.slurm         # 2-hour 1-GPU pipeline verification job
└── requirements.txt
```

---

## Step 1 — Clone to scratch (NEVER use home directory)

```bash
cd /scratch/lustre/users/$USER
git clone https://github.com/YOUR_USERNAME/sr3_project.git
cd sr3_project
```

---

## Step 2 — Load the GPU Python module

```bash
module load applications/eng/gpu/python/conda-26.1.0-python-3.14
```

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Step 3 — Install dependencies

```bash
pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
```

---

## Step 4 — Upload your data

Place GeoTIFF files under scratch:

```
/scratch/lustre/users/$USER/sr3_project/data/
├── naip/         ← NAIP 60cm 4-band GeoTIFFs
├── planet/       ← PlanetScope 3m 4-band GeoTIFFs (co-registered)
└── test/
    ├── naip/     ← held-out NAIP tiles
    └── planet/   ← held-out Planet tiles (matching filenames)
```

File naming: matching Planet and NAIP files must share the same filename
(e.g. `tile_001.tif` in both `planet/` and `naip/`).

---

## Step 5 — Run a debug job first (always do this)

```bash
mkdir -p /scratch/lustre/users/$USER/sr3_project/logs
sbatch debug.slurm
```

Monitor:
```bash
squeue -u $USER
tail -f /scratch/lustre/users/$USER/sr3_project/logs/debug.*.out
```

Expected output if pipeline is healthy:
```
GPU check:  NVIDIA L40  47.999... GB
Building patches ...
Debug training (1 GPU, 1000 iters) ...
  iter      100 | loss 0.54321 | lr 1.00e-04 | ...
  ...
  iter     1000 | loss 0.38712 | ...
Debug complete.
```

---

## Step 6 — Submit the full training job

```bash
sbatch train.slurm
```

You'll receive:
```
Submitted batch job 12345
```

The Slurm script runs all 5 phases sequentially in one 72-hour job:
- **Phase 1** — Build patch dataset (CPU, ~2–4h depending on data size)
- **Phase 2** — Train Model 1: NAIP baseline (2× L40, ~24–30h)
- **Phase 3** — Fine-tune Models 2–5 (2× L40, ~4× iterations each)
- **Phase 4** — Train Models 6–9 from scratch (2× L40)
- **Phase 5** — Evaluate all models, save CSV + plots

---

## Step 7 — Monitor training

```bash
# Check job status
squeue -u $USER

# Live log tail
tail -f /scratch/lustre/users/$USER/sr3_project/logs/train.12345.out

# GPU utilisation (inside interactive job)
srun --gres=gpu:1 --partition=gpu1 --time=00:10:00 --pty bash -i
nvidia-smi -l 2

# Memory usage report (KENET tool)
jobmem
```

---

## Step 8 — Run inference on a new Planet image

```bash
python inference.py \
    --checkpoint /scratch/lustre/users/$USER/sr3_project/checkpoints/model9_scratch_100pct_final.pt \
    --input      /scratch/lustre/users/$USER/sr3_project/data/test/planet/my_scene.tif \
    --output     /scratch/lustre/users/$USER/sr3_project/results/my_scene_sr.tif \
    --n_steps    200
```

Use `--n_steps 1000` for maximum quality (slower).

---

## Resume interrupted training

If a job was cancelled, resume from the latest checkpoint:

```bash
# Find latest checkpoint
ls -lt /scratch/lustre/users/$USER/sr3_project/checkpoints/model1_naip_naip/

# Add --resume flag to train.slurm or run manually:
python train.py \
    --mode train_model1 \
    --resume /scratch/lustre/users/$USER/sr3_project/checkpoints/model1_naip_naip/iter_00250000.pt \
    ...
```

---

## Resource configuration rationale

| Resource | Value | Reason |
|---|---|---|
| `--gres=gpu:2` | Both L40s | DDP doubles effective batch; halves wall time |
| `--mem=300000` | 300 GB | Patch loading + DataLoader prefetch buffers |
| `--cpus-per-task=48` | 48 cores | 16 DataLoader workers × 2 GPU processes + headroom |
| `--time=72:00:00` | 72 h | Paper reports ~72h for 1M-iteration Model 1 |
| `batch_size=64` | 32/GPU | Fills 48 GB L40 VRAM for 128px patches |
| `workers=16` | 8/GPU | Keeps GPU feed-starved minimised |

---

## HPC best-practice checklist

- ✅ All data and checkpoints on `/scratch/lustre/users/$USER/` (never `$HOME`)
- ✅ Patch extraction done once and reused across all 9 models
- ✅ Checkpoints saved every 10,000 iterations with 3-checkpoint rolling window
- ✅ `torchrun --nproc_per_node=2` for DistributedDataParallel across both L40s
- ✅ Mixed precision (AMP) via `GradScaler` for memory efficiency
- ✅ `CosineAnnealingLR` scheduler across full 1M iterations
- ✅ `jobmem` called at end of job to tune memory for future runs
- ✅ Debug job validates full pipeline before committing to 72-hour run

---

## Expected results (from Wang et al. 2026)

| Model | PSNR (dB) | SSIM | NDVI Pearson-R |
|---|---|---|---|
| Bicubic baseline | ~13 | ~0.40 | ~0.70 |
| Model 1 (NAIP only) | 27.28 | 0.72 | — |
| Model 9 (Scratch 100%) | 16.85 | ~0.55 | ~0.85 |

Cross-platform SR is harder than same-source; expect PSNR drop of ~10 dB vs Model 1.
