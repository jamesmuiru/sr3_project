"""
inference.py
============
Apply a trained SR3 model to a full Planet GeoTIFF.
Uses overlapping 128×128 patch inference with Gaussian-weighted averaging
for seamless stitching.

Usage:
    python inference.py \\
        --checkpoint /scratch/.../checkpoints/model9_scratch_100pct_final.pt \\
        --input      /scratch/.../data/test/planet/scene.tif \\
        --output     /scratch/.../results/scene_sr.tif \\
        --n_steps    200
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import rasterio

from dataset import (read_geotiff_bands, normalise_image, upsample_to_hr)
from model import build_sr3_model


def load_model(ckpt_path, device, patch_size=128):
    model = build_sr3_model(image_size=patch_size).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def make_gaussian_weight(patch_size):
    """Gaussian window for smooth patch blending."""
    sigma = patch_size / 4.0
    ax = np.arange(patch_size) - patch_size / 2.0
    xx, yy = np.meshgrid(ax, ax)
    w = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    w = w / w.max()
    return w.astype(np.float32)


def super_resolve(model, planet_tif_path, output_tif_path,
                  patch_size=128, stride=64, n_steps=200,
                  scale_factor=5, device='cuda'):
    """
    Tile-based SR over an entire Planet GeoTIFF with Gaussian blending.
    """
    with rasterio.open(planet_tif_path) as src:
        planet_raw = np.stack(
            [src.read(b) for b in (1, 2, 3, 4)], axis=-1).astype(np.float32)
        src_profile = src.profile.copy()

    planet_norm = normalise_image(planet_raw)
    H, W, C     = planet_norm.shape

    target_H = H * scale_factor
    target_W = W * scale_factor
    planet_up = upsample_to_hr(planet_norm, (target_H, target_W))

    output  = np.zeros((target_H, target_W, C), dtype=np.float32)
    weights = np.zeros((target_H, target_W, 1), dtype=np.float32)
    gauss   = make_gaussian_weight(patch_size)[..., np.newaxis]   # [H,W,1]

    n_patches = (
        len(range(0, target_H - patch_size + 1, stride)) *
        len(range(0, target_W - patch_size + 1, stride))
    )
    done = 0

    for y in range(0, target_H - patch_size + 1, stride):
        for x in range(0, target_W - patch_size + 1, stride):
            lr_p = planet_up[y:y + patch_size, x:x + patch_size]
            lr_t = torch.from_numpy(
                lr_p.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
            lr_t = lr_t * 2 - 1

            with torch.no_grad():
                sr_t = model.sample(lr_t, n_steps=n_steps)

            sr_np = sr_t.squeeze(0).cpu().permute(1, 2, 0).numpy()
            sr_np = ((sr_np + 1.0) / 2.0).clip(0, 1)

            output[y:y+patch_size, x:x+patch_size]  += sr_np * gauss
            weights[y:y+patch_size, x:x+patch_size] += gauss

            done += 1
            if done % 100 == 0:
                print(f'  [{done}/{n_patches}] patches processed')

    output = output / np.maximum(weights, 1e-8)

    # Write GeoTIFF
    profile = src_profile.copy()
    profile.update(dict(
        height=target_H, width=target_W,
        count=C, dtype='float32',
        transform=rasterio.transform.from_bounds(
            *rasterio.transform.array_bounds(H, W, src_profile['transform']),
            target_W, target_H
        ),
    ))
    Path(output_tif_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_tif_path, 'w', **profile) as dst:
        for b in range(C):
            dst.write(output[..., b], b + 1)

    print(f'\n  Input : {H}×{W} px  (3m Planet)')
    print(f'  Output: {target_H}×{target_W} px  (60cm SR)')
    print(f'  Saved → {output_tif_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--input',      required=True)
    p.add_argument('--output',     required=True)
    p.add_argument('--patch_size', type=int, default=128)
    p.add_argument('--stride',     type=int, default=64)
    p.add_argument('--n_steps',    type=int, default=200,
                   help='1000 for best quality (slower)')
    p.add_argument('--scale',      type=int, default=5)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    model = load_model(args.checkpoint, device, patch_size=args.patch_size)
    super_resolve(
        model,
        planet_tif_path=args.input,
        output_tif_path=args.output,
        patch_size=args.patch_size,
        stride=args.stride,
        n_steps=args.n_steps,
        scale_factor=args.scale,
        device=device,
    )


if __name__ == '__main__':
    main()
