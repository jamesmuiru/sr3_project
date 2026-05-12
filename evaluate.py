"""
evaluate.py
===========
Evaluation metrics and full model comparison for SR3 satellite imagery.
Replicates Wang et al. (2026) Tables 1–2 and Figures 5–7.

Usage:
    python evaluate.py --model_dir /scratch/.../checkpoints \\
                       --data_dir  /scratch/.../data        \\
                       --results_dir /scratch/.../results
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # headless on HPC
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import pearsonr
from skimage.metrics import (
    peak_signal_noise_ratio as psnr,
    structural_similarity   as ssim,
)

import torch

from dataset import (read_geotiff_bands, normalise_image,
                     upsample_to_hr, extract_patches)
from model import build_sr3_model


# ------------------------------------------------------------------ #
#  Metric helpers                                                      #
# ------------------------------------------------------------------ #

def tensor_to_numpy(t):
    """[-1,1] tensor [C,H,W] → [H,W,C] float32 [0,1]."""
    t = t.detach().cpu()
    t = ((t + 1.0) / 2.0).clamp(0, 1)
    return t.permute(1, 2, 0).numpy()


def compute_ndvi(img_hwc):
    R, NIR = img_hwc[..., 0].astype(np.float32), img_hwc[..., 3].astype(np.float32)
    return (NIR - R) / (NIR + R + 1e-8)


def evaluate_image_quality(sr, hr):
    """Average PSNR/SSIM/MSE over all bands. Both inputs [H,W,C] in [0,1]."""
    results = dict(psnr=[], ssim=[], mse=[])
    for c in range(sr.shape[-1]):
        s, h = sr[..., c], hr[..., c]
        results['psnr'].append(psnr(h, s, data_range=1.0))
        results['ssim'].append(ssim(h, s, data_range=1.0))
        results['mse'].append(float(np.mean((h - s) ** 2)))
    return {
        'psnr': float(np.mean(results['psnr'])),
        'ssim': float(np.mean(results['ssim'])),
        'mse':  float(np.mean(results['mse'])) * 65025,
    }


def evaluate_ndvi(sr, hr):
    """NDVI-level metrics. Both inputs [H,W,4] in [0,1]."""
    ndvi_sr = compute_ndvi(sr)
    ndvi_hr = compute_ndvi(hr)
    ndvi_sr_01 = (ndvi_sr + 1) / 2
    ndvi_hr_01 = (ndvi_hr + 1) / 2
    r, _ = pearsonr(ndvi_hr.ravel(), ndvi_sr.ravel())
    return {
        'ndvi_psnr':     float(psnr(ndvi_hr_01, ndvi_sr_01, data_range=1.0)),
        'ndvi_ssim':     float(ssim(ndvi_hr_01, ndvi_sr_01, data_range=1.0)),
        'ndvi_mse':      float(np.mean((ndvi_hr - ndvi_sr) ** 2)) * 65025,
        'ndvi_pearson_r': float(r),
    }


# ------------------------------------------------------------------ #
#  Model evaluation                                                    #
# ------------------------------------------------------------------ #

def load_model(ckpt_path, device, patch_size=128):
    model = build_sr3_model(image_size=patch_size).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def evaluate_model(model, planet_test_dir, naip_test_dir,
                   model_name, n_samples=50, n_diffusion_steps=200,
                   patch_size=128, device='cuda'):
    planet_files = sorted(Path(planet_test_dir).glob('*.tif'))[:n_samples]
    all_m, all_n = [], []

    for pf in planet_files:
        naip_f = Path(naip_test_dir) / pf.name
        if not naip_f.exists():
            continue
        planet_norm = normalise_image(read_geotiff_bands(pf)[0])
        naip_norm   = normalise_image(read_geotiff_bands(naip_f)[0])
        planet_up   = upsample_to_hr(planet_norm, naip_norm.shape[:2])

        for hr_p, lr_p in extract_patches(naip_norm, planet_up, patch_size, patch_size):
            lr_t = torch.from_numpy(
                lr_p.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
            lr_t = lr_t * 2 - 1
            with torch.no_grad():
                sr_t = model.sample(lr_t, n_steps=n_diffusion_steps)
            sr_np = tensor_to_numpy(sr_t.squeeze(0))
            all_m.append(evaluate_image_quality(sr_np, hr_p))
            all_n.append(evaluate_ndvi(sr_np, hr_p))

    def avg(lst, k): return float(np.mean([x[k] for x in lst]))
    result = {
        'model':         model_name,
        'psnr':          avg(all_m, 'psnr'),
        'ssim':          avg(all_m, 'ssim'),
        'mse':           avg(all_m, 'mse'),
        'ndvi_psnr':     avg(all_n, 'ndvi_psnr'),
        'ndvi_ssim':     avg(all_n, 'ndvi_ssim'),
        'ndvi_mse':      avg(all_n, 'ndvi_mse'),
        'ndvi_pearson_r':avg(all_n, 'ndvi_pearson_r'),
        'n_patches':     len(all_m),
    }
    print(f'  {model_name:<42} PSNR={result["psnr"]:.2f}  '
          f'SSIM={result["ssim"]:.3f}  NDVI-R={result["ndvi_pearson_r"]:.3f}')
    return result


def evaluate_bicubic(planet_test_dir, naip_test_dir, n_samples=50, patch_size=128):
    planet_files = sorted(Path(planet_test_dir).glob('*.tif'))[:n_samples]
    all_m, all_n = [], []
    for pf in planet_files:
        naip_f = Path(naip_test_dir) / pf.name
        if not naip_f.exists():
            continue
        planet_norm = normalise_image(read_geotiff_bands(pf)[0])
        naip_norm   = normalise_image(read_geotiff_bands(naip_f)[0])
        bicubic_up  = upsample_to_hr(planet_norm, naip_norm.shape[:2], mode='bicubic')
        for hr_p, lr_p in extract_patches(naip_norm, bicubic_up, patch_size, patch_size):
            all_m.append(evaluate_image_quality(lr_p, hr_p))
            all_n.append(evaluate_ndvi(lr_p, hr_p))
    def avg(lst, k): return float(np.mean([x[k] for x in lst]))
    r = {'model': 'Bicubic (baseline)',
         'psnr': avg(all_m,'psnr'), 'ssim': avg(all_m,'ssim'), 'mse': avg(all_m,'mse'),
         'ndvi_psnr': avg(all_n,'ndvi_psnr'), 'ndvi_ssim': avg(all_n,'ndvi_ssim'),
         'ndvi_mse': avg(all_n,'ndvi_mse'), 'ndvi_pearson_r': avg(all_n,'ndvi_pearson_r'),
         'n_patches': len(all_m)}
    print(f'  {"Bicubic":<42} PSNR={r["psnr"]:.2f}  SSIM={r["ssim"]:.3f}')
    return r


# ------------------------------------------------------------------ #
#  Visualisation                                                       #
# ------------------------------------------------------------------ #

def plot_psnr_comparison(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    models = df['model'].tolist()
    colours = ['#6B8E9F'] + ['#E07B54'] * 4 + ['#5D9E6B'] * 4
    colours = colours[:len(models)]

    for ax, col, title in [
        (axes[0], 'psnr',      'PSNR (dB) — Image Level'),
        (axes[1], 'ndvi_psnr', 'PSNR (dB) — NDVI Level'),
    ]:
        vals = df[col].tolist()
        bars = ax.barh(range(len(models)), vals, color=colours)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models, fontsize=8)
        ax.set_xlabel('PSNR (dB)')
        ax.set_title(title, fontweight='bold')
        ax.axvline(20, color='red', ls='--', alpha=0.5, label='20 dB')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    f'{v:.2f}', va='center', fontsize=7)

    legend = [Patch(facecolor='#6B8E9F', label='Baseline'),
              Patch(facecolor='#E07B54', label='Fine-tuned'),
              Patch(facecolor='#5D9E6B', label='Scratch')]
    axes[0].legend(handles=legend, loc='lower right', fontsize=8)
    plt.tight_layout()
    out = Path(out_dir) / 'psnr_comparison.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved {out}')


def print_summary(df):
    print(f'\n{"="*72}')
    print(' FINAL EVALUATION SUMMARY')
    print(f'{"="*72}')
    print(f'{"Model":<45} {"PSNR":>7} {"SSIM":>6} {"MSE":>10} {"NDVI-R":>8}')
    print('-' * 72)
    for _, row in df.iterrows():
        print(f'{row["model"]:<45} {row["psnr"]:>7.2f} {row["ssim"]:>6.3f}'
              f' {row["mse"]:>10.1f} {row["ndvi_pearson_r"]:>8.3f}')
    print('=' * 72)
    best_psnr = df.loc[df['psnr'].idxmax(), 'model']
    best_ndvi = df.loc[df['ndvi_pearson_r'].idxmax(), 'model']
    print(f'\n  Best PSNR:           {best_psnr}')
    print(f'  Best NDVI Pearson-R: {best_ndvi}')


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_dir',   default='/scratch/lustre/users/$USER/sr3_project/checkpoints')
    p.add_argument('--data_dir',    default='/scratch/lustre/users/$USER/sr3_project/data')
    p.add_argument('--results_dir', default='/scratch/lustre/users/$USER/sr3_project/results')
    p.add_argument('--n_samples',   type=int, default=50)
    p.add_argument('--n_steps',     type=int, default=200)
    p.add_argument('--patch_size',  type=int, default=128)
    args = p.parse_args()

    for attr in ('model_dir', 'data_dir', 'results_dir'):
        setattr(args, attr, os.path.expandvars(getattr(args, attr)))

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    planet_test = Path(args.data_dir) / 'test' / 'planet'
    naip_test   = Path(args.data_dir) / 'test' / 'naip'
    model_dir   = Path(args.model_dir)

    print('Running evaluation...')
    results = [evaluate_bicubic(planet_test, naip_test,
                                n_samples=args.n_samples,
                                patch_size=args.patch_size)]

    model_specs = [
        ('model1_final.pt',                'Model 1 (NAIP Pre-trained)'),
        ('model2_finetuned_25pct_final.pt', 'Model 2 (Finetuned 25%)'),
        ('model3_finetuned_50pct_final.pt', 'Model 3 (Finetuned 50%)'),
        ('model4_finetuned_75pct_final.pt', 'Model 4 (Finetuned 75%)'),
        ('model5_finetuned_100pct_final.pt','Model 5 (Finetuned 100%)'),
        ('model6_scratch_25pct_final.pt',   'Model 6 (Scratch 25%)'),
        ('model7_scratch_50pct_final.pt',   'Model 7 (Scratch 50%)'),
        ('model8_scratch_75pct_final.pt',   'Model 8 (Scratch 75%)'),
        ('model9_scratch_100pct_final.pt',  'Model 9 (Scratch 100%)'),
    ]

    for fname, label in model_specs:
        ckpt = model_dir / fname
        if not ckpt.exists():
            print(f'  Skipping {label} — checkpoint not found.')
            continue
        model = load_model(ckpt, device, patch_size=args.patch_size)
        results.append(evaluate_model(
            model, planet_test, naip_test, label,
            n_samples=args.n_samples,
            n_diffusion_steps=args.n_steps,
            patch_size=args.patch_size,
            device=device,
        ))

    df = pd.DataFrame(results)
    csv_out = Path(args.results_dir) / 'evaluation_results.csv'
    df.to_csv(csv_out, index=False)
    print(f'\nResults saved → {csv_out}')

    plot_psnr_comparison(df, args.results_dir)
    print_summary(df)


if __name__ == '__main__':
    main()
