"""
train.py
========
Production training script for SR3 satellite super-resolution.
Runs on KENET HPC (2× NVIDIA L40 48 GB per node, 96 cores, 355 GB RAM).

Usage (single node, 2 GPUs — recommended):
    torchrun --standalone --nproc_per_node=2 train.py [--args]

Usage (single GPU fallback):
    python train.py [--args]

Environment:
    module load applications/eng/gpu/python/conda-26.1.0-python-3.14
"""

import argparse
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from dataset import SRPatchDataset, build_naip_naip_pairs, build_planet_naip_pairs
from model import build_sr3_model


# ------------------------------------------------------------------ #
#  Configuration                                                       #
# ------------------------------------------------------------------ #

def get_args():
    p = argparse.ArgumentParser(description='SR3 Satellite Super-Resolution — KENET HPC')

    # Paths (all under scratch)
    p.add_argument('--data_dir',   default='/scratch/lustre/users/$USER/sr3_project/data')
    p.add_argument('--model_dir',  default='/scratch/lustre/users/$USER/sr3_project/checkpoints')
    p.add_argument('--log_dir',    default='/scratch/lustre/users/$USER/sr3_project/logs')
    p.add_argument('--results_dir',default='/scratch/lustre/users/$USER/sr3_project/results')

    # Mode
    p.add_argument('--mode', choices=[
        'build_patches', 'train_model1',
        'finetune',       'scratch',
        'all'
    ], default='all')
    p.add_argument('--fraction', type=float, default=1.0,
                   help='Fraction of Planet/NAIP pairs to use (0–1)')
    p.add_argument('--model_num', type=int, default=None,
                   help='Model number (2–9) for fine-tune/scratch modes')
    p.add_argument('--resume',    default=None,
                   help='Path to checkpoint to resume from')

    # Training hyperparameters — tuned for 2× L40 (48 GB each)
    p.add_argument('--batch_size',     type=int,   default=64)   # 32/GPU × 2
    p.add_argument('--max_iterations', type=int,   default=1_000_000)
    p.add_argument('--lr',             type=float, default=1e-4)
    p.add_argument('--workers',        type=int,   default=16)   # 8/GPU × 2
    p.add_argument('--save_every',     type=int,   default=10_000)
    p.add_argument('--log_every',      type=int,   default=500)
    p.add_argument('--val_every',      type=int,   default=5_000)

    # Model architecture
    p.add_argument('--patch_size',    type=int, default=128)
    p.add_argument('--base_channels', type=int, default=64)
    p.add_argument('--n_res_blocks',  type=int, default=2)
    p.add_argument('--T',             type=int, default=1000)

    return p.parse_args()


# ------------------------------------------------------------------ #
#  Distributed setup helpers                                           #
# ------------------------------------------------------------------ #

def setup_ddp():
    """Initialise process group for DistributedDataParallel."""
    dist.init_process_group(backend='nccl')
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size


def cleanup_ddp():
    dist.destroy_process_group()


def is_main(rank):
    return rank == 0


# ------------------------------------------------------------------ #
#  Checkpoint helpers                                                  #
# ------------------------------------------------------------------ #

def save_checkpoint(model, optimizer, scaler, iteration, path, metadata=None):
    # Unwrap DDP if needed
    m = model.module if isinstance(model, DDP) else model
    torch.save({
        'iteration':            iteration,
        'model_state_dict':     m.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scaler_state_dict':    scaler.state_dict(),
        'metadata':             metadata or {},
    }, path)
    print(f'  [ckpt] Saved → {path}')


def load_checkpoint(model, path, optimizer=None, scaler=None, device='cpu'):
    ckpt = torch.load(path, map_location=device)
    m = model.module if isinstance(model, DDP) else model
    m.load_state_dict(ckpt['model_state_dict'])
    if optimizer and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scaler and 'scaler_state_dict' in ckpt:
        scaler.load_state_dict(ckpt['scaler_state_dict'])
    it = ckpt.get('iteration', 0)
    print(f'  [ckpt] Loaded {path} (iter {it:,})')
    return it


# ------------------------------------------------------------------ #
#  Training loop                                                       #
# ------------------------------------------------------------------ #

def train(
    model_name,
    patch_dir,
    args,
    rank,
    world_size,
    pretrained_path=None,
    freeze_encoder=False,
):
    device = torch.device(f'cuda:{rank}')

    # ---- Model ----
    model = build_sr3_model(
        base_channels  = args.base_channels,
        n_res_blocks   = args.n_res_blocks,
        image_size     = args.patch_size,
        T              = args.T,
    ).to(device)

    scaler    = GradScaler()
    start_iter = 0

    if pretrained_path and Path(pretrained_path).exists():
        opt_tmp = Adam(model.parameters(), lr=args.lr)
        start_iter = load_checkpoint(model, pretrained_path, opt_tmp, device=device)
        del opt_tmp

    if freeze_encoder:
        for name, p in model.unet.named_parameters():
            if 'down' in name or 'input' in name:
                p.requires_grad = False
        if is_main(rank):
            print('  Encoder frozen for fine-tuning.')

    model = DDP(model, device_ids=[rank], find_unused_parameters=False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(trainable, lr=args.lr, betas=(0.9, 0.99))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_iterations, eta_min=1e-6)

    # ---- DataLoader with DistributedSampler ----
    dataset = SRPatchDataset(
        patch_dir,
        fraction=args.fraction,
        augment=True,
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size,
                                  rank=rank, shuffle=True, drop_last=True)
    loader  = DataLoader(
        dataset,
        batch_size=args.batch_size // world_size,   # per-GPU batch
        sampler=sampler,
        num_workers=args.workers // world_size,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    ckpt_dir = Path(args.model_dir) / model_name
    if is_main(rank):
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=Path(args.log_dir) / model_name) if is_main(rank) else None

    if is_main(rank):
        print(f'\n{"="*65}')
        print(f' Training: {model_name}')
        print(f'  GPUs         : {world_size}  (ranks 0–{world_size-1})')
        print(f'  Batch/GPU    : {args.batch_size // world_size}  '
              f'(global {args.batch_size})')
        print(f'  Workers/GPU  : {args.workers // world_size}')
        print(f'  Max iters    : {args.max_iterations:,}')
        print(f'  Patch dir    : {patch_dir}')
        print(f'  Fraction     : {args.fraction*100:.0f}%')
        print(f'  Pretrained   : {pretrained_path or "None (scratch)"}')
        print(f'{"="*65}\n')

    iteration  = start_iter
    t0         = time.time()
    run_loss   = 0.0

    while iteration < args.max_iterations:
        sampler.set_epoch(iteration)   # shuffle per epoch in DDP

        for batch in loader:
            if iteration >= args.max_iterations:
                break

            hr = batch['hr'].to(device, non_blocking=True)
            lr = batch['lr'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast():
                loss = model.module.compute_loss(hr, lr)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            run_loss  += loss.item()
            iteration += 1

            # Logging (main rank only)
            if is_main(rank) and iteration % args.log_every == 0:
                avg  = run_loss / args.log_every
                lr_v = scheduler.get_last_lr()[0]
                elapsed_h = (time.time() - t0) / 3600
                its_s = args.log_every / max(time.time() - t0, 1)
                if writer:
                    writer.add_scalar('train/loss', avg, iteration)
                    writer.add_scalar('train/lr',   lr_v, iteration)
                print(f'  iter {iteration:>8,} | loss {avg:.5f} | '
                      f'lr {lr_v:.2e} | {elapsed_h:.1f}h elapsed')
                run_loss = 0.0
                t0 = time.time()

            # Checkpoint (main rank only)
            if is_main(rank) and iteration % args.save_every == 0:
                ckpt_path = ckpt_dir / f'iter_{iteration:08d}.pt'
                save_checkpoint(model, optimizer, scaler, iteration, ckpt_path,
                                metadata={'model_name': model_name,
                                          'fraction': args.fraction})
                # Keep only latest 3 checkpoints to save disk
                old = sorted(ckpt_dir.glob('iter_*.pt'))[:-3]
                for f in old:
                    f.unlink(missing_ok=True)

        # Sync all ranks before next epoch
        if world_size > 1:
            dist.barrier()

    # Final checkpoint
    if is_main(rank):
        final_path = Path(args.model_dir) / f'{model_name}_final.pt'
        save_checkpoint(model, optimizer, scaler, iteration, final_path,
                        metadata={'model_name': model_name, 'fraction': args.fraction})
        print(f'\n  Training complete: {model_name}')
        if writer:
            writer.close()

    return final_path if is_main(rank) else None


# ------------------------------------------------------------------ #
#  Patch building (single-process, CPU)                                #
# ------------------------------------------------------------------ #

def run_patch_building(args):
    data_dir  = Path(args.data_dir)
    patch_dir = data_dir / 'patches'

    print('Building NAIP↔NAIP patches (Model 1 baseline)...')
    build_naip_naip_pairs(
        naip_dir   = data_dir / 'naip',
        out_dir    = patch_dir / 'naip_naip',
        patch_size = args.patch_size,
        stride     = args.patch_size // 2,
    )

    print('\nBuilding Planet↔NAIP patches (cross-platform)...')
    build_planet_naip_pairs(
        planet_dir = data_dir / 'planet',
        naip_dir   = data_dir / 'naip',
        out_dir    = patch_dir / 'planet_naip',
        patch_size = args.patch_size,
        stride     = args.patch_size // 2,
    )


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #

def main():
    args = get_args()

    # Expand $USER in paths
    for attr in ('data_dir', 'model_dir', 'log_dir', 'results_dir'):
        setattr(args, attr, os.path.expandvars(getattr(args, attr)))

    # Create output directories
    for d in (args.model_dir, args.log_dir, args.results_dir):
        Path(d).mkdir(parents=True, exist_ok=True)

    data_dir  = Path(args.data_dir)
    patch_dir = data_dir / 'patches'

    # ----- Patch building (no GPU needed) -----
    if args.mode in ('build_patches', 'all'):
        run_patch_building(args)
        if args.mode == 'build_patches':
            return

    # ----- DDP initialisation -----
    use_ddp = (
        'RANK' in os.environ and
        'WORLD_SIZE' in os.environ and
        torch.cuda.device_count() > 1
    )
    if use_ddp:
        rank, world_size = setup_ddp()
    else:
        rank, world_size = 0, max(1, torch.cuda.device_count())
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

    device = f'cuda:{rank}' if torch.cuda.is_available() else 'cpu'

    fractions   = [0.25, 0.50, 0.75, 1.00]
    model1_path = Path(args.model_dir) / 'model1_final.pt'

    # ----- Model 1: NAIP baseline -----
    if args.mode in ('train_model1', 'all'):
        final = train(
            model_name     = 'model1_naip_naip',
            patch_dir      = patch_dir / 'naip_naip',
            args           = args,
            rank           = rank,
            world_size     = world_size,
            pretrained_path= args.resume,
        )
        if is_main(rank) and final:
            shutil.copy(final, model1_path)

    # ----- Models 2–5: fine-tune from Model 1 -----
    if args.mode in ('finetune', 'all'):
        for i, frac in enumerate(fractions):
            num = i + 2
            if args.model_num and args.model_num != num:
                continue
            train(
                model_name     = f'model{num}_finetuned_{int(frac*100)}pct',
                patch_dir      = patch_dir / 'planet_naip',
                args           = args,
                rank           = rank,
                world_size     = world_size,
                pretrained_path= str(model1_path),
                freeze_encoder = False,
            )
            if is_main(rank):
                orig_frac  = args.fraction
                args.fraction = frac
            args.fraction = frac

    # ----- Models 6–9: train from scratch -----
    if args.mode in ('scratch', 'all'):
        for i, frac in enumerate(fractions):
            num = i + 6
            if args.model_num and args.model_num != num:
                continue
            args.fraction = frac
            train(
                model_name     = f'model{num}_scratch_{int(frac*100)}pct',
                patch_dir      = patch_dir / 'planet_naip',
                args           = args,
                rank           = rank,
                world_size     = world_size,
                pretrained_path= None,
            )

    if use_ddp:
        cleanup_ddp()


if __name__ == '__main__':
    main()
