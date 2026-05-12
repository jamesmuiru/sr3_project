"""
dataset.py
==========
Importable dataset classes for SR3 satellite super-resolution.
Must live in a standalone .py file (not a notebook) to support
multi-worker DataLoader on HPC (avoids AttributeError on __main__).

PlanetScope (3m LR) → NAIP (60cm HR) — 5× spatial enhancement.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import rasterio


# ------------------------------------------------------------------ #
#  GeoTIFF / normalisation utilities                                  #
# ------------------------------------------------------------------ #

def read_geotiff_bands(path, bands=(1, 2, 3, 4)):
    """Read selected bands from a GeoTIFF → float32 [H, W, C]."""
    with rasterio.open(path) as src:
        imgs = [src.read(b).astype(np.float32) for b in bands]
        profile = src.profile
    return np.stack(imgs, axis=-1), profile


def normalise_image(img, percentile=2):
    """Percentile-clip and scale each band to [0, 1]."""
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[-1]):
        lo = np.percentile(img[..., c], percentile)
        hi = np.percentile(img[..., c], 100 - percentile)
        out[..., c] = np.clip((img[..., c] - lo) / (hi - lo + 1e-8), 0, 1)
    return out


def downsample_naip_to_planet(naip_img, scale=5):
    """Nearest-neighbour downsample [H,W,C] → [H//s, W//s, C]."""
    H, W, C = naip_img.shape
    t = torch.from_numpy(naip_img.transpose(2, 0, 1)).unsqueeze(0)
    t_down = F.interpolate(t, size=(H // scale, W // scale), mode='nearest')
    return t_down.squeeze(0).numpy().transpose(1, 2, 0)


def upsample_to_hr(lr_img, hr_size, mode='bicubic'):
    """Bicubic upsample [H,W,C] → [hr_size[0], hr_size[1], C]."""
    t = torch.from_numpy(lr_img.transpose(2, 0, 1)).unsqueeze(0).float()
    t_up = F.interpolate(t, size=hr_size, mode=mode, align_corners=False)
    return t_up.squeeze(0).numpy().transpose(1, 2, 0)


def extract_patches(hr_img, lr_img, patch_size=128, stride=64):
    """Extract overlapping patch pairs → list of (hr_patch, lr_patch)."""
    H, W, _ = hr_img.shape
    patches = []
    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            patches.append((
                hr_img[y:y + patch_size, x:x + patch_size],
                lr_img[y:y + patch_size, x:x + patch_size],
            ))
    return patches


# ------------------------------------------------------------------ #
#  Patch-building functions (run once before training)                #
# ------------------------------------------------------------------ #

def build_naip_naip_pairs(naip_dir, out_dir, patch_size=128, stride=64,
                           scale=5, max_files=None):
    """
    Build same-source (NAIP ↔ downsampled NAIP) patch pairs → Model 1 baseline.
    Saves compressed .npz files {'hr': ..., 'lr': ...}.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_files = sorted(Path(naip_dir).glob('**/*.tif'))
    if max_files:
        tif_files = tif_files[:max_files]

    total = 0
    for i, f in enumerate(tif_files):
        try:
            hr_raw, _ = read_geotiff_bands(f)
            hr_norm = normalise_image(hr_raw)
            lr_down = downsample_naip_to_planet(hr_norm, scale=scale)
            lr_up   = upsample_to_hr(lr_down, hr_norm.shape[:2])
            for j, (hr_p, lr_p) in enumerate(
                    extract_patches(hr_norm, lr_up, patch_size, stride)):
                np.savez_compressed(
                    out_dir / f'pair_{i:05d}_{j:05d}.npz',
                    hr=hr_p.astype(np.float16),
                    lr=lr_p.astype(np.float16))
                total += 1
        except Exception as e:
            print(f'  Warning: skipping {f.name} — {e}')
        if (i + 1) % 10 == 0:
            print(f'  Processed {i+1}/{len(tif_files)} NAIP files | {total:,} pairs')

    print(f'NAIP-NAIP pairs complete: {total:,} patches → {out_dir}')
    return total


def build_planet_naip_pairs(planet_dir, naip_dir, out_dir,
                             patch_size=128, stride=64, max_files=None):
    """
    Build cross-platform (Planet ↔ NAIP) patch pairs.
    Assumes co-registered GeoTIFFs with matching filenames.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    planet_files = sorted(Path(planet_dir).glob('**/*.tif'))
    if max_files:
        planet_files = planet_files[:max_files]

    total = 0
    for i, pf in enumerate(planet_files):
        naip_f = Path(naip_dir) / pf.name
        if not naip_f.exists():
            matches = list(Path(naip_dir).glob(f'{pf.stem}*.tif'))
            if not matches:
                print(f'  Warning: no NAIP match for {pf.name}, skipping.')
                continue
            naip_f = matches[0]
        try:
            planet_norm = normalise_image(read_geotiff_bands(pf)[0])
            naip_norm   = normalise_image(read_geotiff_bands(naip_f)[0])
            planet_up   = upsample_to_hr(planet_norm, naip_norm.shape[:2])
            for j, (hr_p, lr_p) in enumerate(
                    extract_patches(naip_norm, planet_up, patch_size, stride)):
                np.savez_compressed(
                    out_dir / f'pair_{i:05d}_{j:05d}.npz',
                    hr=hr_p.astype(np.float16),
                    lr=lr_p.astype(np.float16))
                total += 1
        except Exception as e:
            print(f'  Warning: skipping {pf.name} — {e}')
        if (i + 1) % 10 == 0:
            print(f'  Processed {i+1}/{len(planet_files)} Planet files | {total:,} pairs')

    print(f'Planet-NAIP pairs complete: {total:,} patches → {out_dir}')
    return total


# ------------------------------------------------------------------ #
#  PyTorch Dataset                                                     #
# ------------------------------------------------------------------ #

class SRPatchDataset(Dataset):
    """
    Dataset for SR3 training from pre-extracted .npz patch pairs.

    Each sample: {'lr': [C,H,W] in [-1,1], 'hr': [C,H,W] in [-1,1]}

    Args:
        patch_dir : directory containing *.npz files
        fraction  : fraction of patches to use (0, 1]
        augment   : random H/V flips
        seed      : reproducible sub-sampling
    """

    def __init__(self, patch_dir, fraction=1.0, augment=True, seed=42):
        self.augment = augment
        self.files = sorted(Path(patch_dir).glob('*.npz'))

        if fraction < 1.0:
            rng = np.random.default_rng(seed)
            n = max(1, int(len(self.files) * fraction))
            self.files = rng.choice(self.files, n, replace=False).tolist()

        self.files = [Path(f) for f in self.files]
        print(f'Dataset: {len(self.files):,} patches from {patch_dir}')

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        hr = torch.from_numpy(data['hr'].astype(np.float32).transpose(2, 0, 1))
        lr = torch.from_numpy(data['lr'].astype(np.float32).transpose(2, 0, 1))
        # [0,1] → [-1,1]  (SR3 convention)
        hr = hr * 2.0 - 1.0
        lr = lr * 2.0 - 1.0
        if self.augment:
            if random.random() > 0.5:
                hr, lr = TF.hflip(hr), TF.hflip(lr)
            if random.random() > 0.5:
                hr, lr = TF.vflip(hr), TF.vflip(lr)
        return {'lr': lr, 'hr': hr}


def make_dataloader(patch_dir, fraction=1.0, batch_size=32,
                    augment=True, num_workers=8, pin_memory=True,
                    persistent_workers=True):
    """Return a DataLoader ready for multi-GPU HPC training."""
    ds = SRPatchDataset(patch_dir, fraction=fraction, augment=augment)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=augment,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=(num_workers > 0 and persistent_workers),
        prefetch_factor=2 if num_workers > 0 else None,
    )
