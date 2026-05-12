#!/bin/bash
# ============================================================
#  train.slurm — SR3 Satellite Super-Resolution
#  KENET HPC  |  2× NVIDIA L40 48 GB  |  96 cores  |  355 GB RAM
# ============================================================
#SBATCH -J sr3_train
#SBATCH -o /scratch/lustre/users/%u/sr3_project/logs/train.%j.out
#SBATCH -e /scratch/lustre/users/%u/sr3_project/logs/train.%j.err
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:2               # Use BOTH L40s (48 GB each = 96 GB total)
#SBATCH --cpus-per-task=48         # 48 of the 96 cores (1 per worker + headroom)
#SBATCH --mem=300000               # 300 GB of the 355 GB node RAM
#SBATCH --time=72:00:00            # 72-hour wall time (paper training ~72 h)
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1        # torchrun manages the GPU processes internally

# ============================================================
#  Environment
# ============================================================
module purge
module load applications/eng/gpu/python/conda-26.1.0-python-3.14

# Suppress OpenMP/MKL thread over-subscription warnings
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# NCCL tuning for L40 NVLink / PCIe
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_DEBUG=WARN

# Use scratch for all I/O
SCRATCH=/scratch/lustre/users/$USER/sr3_project
cd $SCRATCH

# ============================================================
#  Create directory layout (idempotent)
# ============================================================
mkdir -p $SCRATCH/data/{naip,planet,test/{naip,planet},patches/{naip_naip,planet_naip}}
mkdir -p $SCRATCH/{checkpoints,logs,results}

# ============================================================
#  Verify GPU visibility
# ============================================================
echo "=== GPU Info ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

python -c "
import torch
print(f'PyTorch   : {torch.__version__}')
print(f'CUDA avail: {torch.cuda.is_available()}')
print(f'GPUs      : {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {p.name}  {p.total_memory/1e9:.0f} GB')
"
echo ""

# ============================================================
#  PHASE 1 — Build patch dataset (CPU only, single process)
#            Skip if patches already exist.
# ============================================================
N_NAIP_PATCHES=$(find $SCRATCH/data/patches/naip_naip   -name "*.npz" 2>/dev/null | wc -l)
N_PLAN_PATCHES=$(find $SCRATCH/data/patches/planet_naip -name "*.npz" 2>/dev/null | wc -l)

if [ "$N_NAIP_PATCHES" -eq 0 ] || [ "$N_PLAN_PATCHES" -eq 0 ]; then
    echo "=== Building patches (Phase 1) ==="
    python train.py --mode build_patches \
        --data_dir   $SCRATCH/data        \
        --model_dir  $SCRATCH/checkpoints \
        --log_dir    $SCRATCH/logs        \
        --results_dir $SCRATCH/results    \
        --patch_size 128
    echo ""
else
    echo "=== Patches already exist (NAIP-NAIP: $N_NAIP_PATCHES, Planet-NAIP: $N_PLAN_PATCHES) ==="
fi

# ============================================================
#  PHASE 2 — Model 1: NAIP baseline (2× L40, DDP)
# ============================================================
echo "=== Phase 2: Training Model 1 (NAIP baseline) ==="
torchrun \
    --standalone \
    --nproc_per_node=2 \
    train.py \
        --mode           train_model1    \
        --data_dir       $SCRATCH/data   \
        --model_dir      $SCRATCH/checkpoints \
        --log_dir        $SCRATCH/logs   \
        --results_dir    $SCRATCH/results \
        --batch_size     64              \
        --workers        16              \
        --lr             1e-4            \
        --max_iterations 1000000         \
        --save_every     10000           \
        --log_every      500             \
        --patch_size     128             \
        --base_channels  64              \
        --n_res_blocks   2               \
        --T              1000

echo ""
echo "=== Phase 2 complete ==="

# ============================================================
#  PHASE 3 — Models 2–5: Fine-tune from Model 1 (2× L40, DDP)
# ============================================================
echo "=== Phase 3: Fine-tuning Models 2–5 ==="
for FRAC in 0.25 0.50 0.75 1.00; do
    MODEL_NUM=$(python -c "f=[0.25,0.50,0.75,1.00]; print(f.index($FRAC)+2)")
    echo "--- Model $MODEL_NUM (fraction=$FRAC) ---"
    torchrun \
        --standalone \
        --nproc_per_node=2 \
        train.py \
            --mode        finetune       \
            --fraction    $FRAC          \
            --model_num   $MODEL_NUM     \
            --data_dir    $SCRATCH/data  \
            --model_dir   $SCRATCH/checkpoints \
            --log_dir     $SCRATCH/logs  \
            --results_dir $SCRATCH/results \
            --batch_size  64             \
            --workers     16             \
            --max_iterations 1000000
done

echo ""
echo "=== Phase 3 complete ==="

# ============================================================
#  PHASE 4 — Models 6–9: Train from scratch (2× L40, DDP)
# ============================================================
echo "=== Phase 4: Scratch Models 6–9 ==="
for FRAC in 0.25 0.50 0.75 1.00; do
    MODEL_NUM=$(python -c "f=[0.25,0.50,0.75,1.00]; print(f.index($FRAC)+6)")
    echo "--- Model $MODEL_NUM (fraction=$FRAC) ---"
    torchrun \
        --standalone \
        --nproc_per_node=2 \
        train.py \
            --mode        scratch        \
            --fraction    $FRAC          \
            --model_num   $MODEL_NUM     \
            --data_dir    $SCRATCH/data  \
            --model_dir   $SCRATCH/checkpoints \
            --log_dir     $SCRATCH/logs  \
            --results_dir $SCRATCH/results \
            --batch_size  64             \
            --workers     16             \
            --max_iterations 1000000
done

echo ""
echo "=== Phase 4 complete ==="

# ============================================================
#  PHASE 5 — Evaluation
# ============================================================
echo "=== Phase 5: Evaluation ==="
python evaluate.py \
    --model_dir   $SCRATCH/checkpoints  \
    --data_dir    $SCRATCH/data         \
    --results_dir $SCRATCH/results      \
    --n_samples   50                    \
    --n_steps     200                   \
    --patch_size  128

echo ""
echo "=== All phases complete. Results in $SCRATCH/results ==="
jobmem
