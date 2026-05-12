#!/bin/bash
# ============================================================
#  debug.slurm — quick 2-hour GPU debug job
#  Use this to verify the pipeline before the full 72-hour run.
#  Trains Model 1 for 1,000 iterations on 100 patches only.
# ============================================================
#SBATCH -J sr3_debug
#SBATCH -o /scratch/lustre/users/%u/sr3_project/logs/debug.%j.out
#SBATCH -e /scratch/lustre/users/%u/sr3_project/logs/debug.%j.err
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1

module purge
module load applications/eng/gpu/python/conda-26.1.0-python-3.14

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

SCRATCH=/scratch/lustre/users/$USER/sr3_project
cd $SCRATCH
mkdir -p $SCRATCH/{data/{naip,planet,patches/{naip_naip,planet_naip}},checkpoints,logs,results}

echo "=== GPU check ==="
python -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory/1e9, 'GB')"

echo ""
echo "=== Building patches (small subset) ==="
python train.py \
    --mode build_patches \
    --data_dir $SCRATCH/data \
    --model_dir $SCRATCH/checkpoints \
    --log_dir $SCRATCH/logs \
    --results_dir $SCRATCH/results

echo ""
echo "=== Debug training (1 GPU, 1000 iters, batch 4) ==="
python train.py \
    --mode           train_model1 \
    --data_dir       $SCRATCH/data \
    --model_dir      $SCRATCH/checkpoints \
    --log_dir        $SCRATCH/logs \
    --results_dir    $SCRATCH/results \
    --batch_size     4 \
    --workers        0 \
    --max_iterations 1000 \
    --save_every     500 \
    --log_every      100 \
    --patch_size     128 \
    --base_channels  32 \
    --n_res_blocks   1

echo "=== Debug complete. Check logs above for errors. ==="
