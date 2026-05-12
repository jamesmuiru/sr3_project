"""
model.py
========
SR3 (Super-Resolution via Iterative Refinement) model.
  - Gaussian noise schedule
  - Conditional U-Net denoiser
  - Forward diffusion q(x_t|x_0)
  - Reverse sampling p_θ(x_{t-1}|x_t, y)

Reference: Saharia et al. (2022) IEEE T-PAMI 45, 4713–4726.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ #
#  Noise schedule                                                      #
# ------------------------------------------------------------------ #

def make_beta_schedule(T, beta_start=1e-4, beta_end=0.02, schedule='linear'):
    if schedule == 'linear':
        return torch.linspace(beta_start, beta_end, T)
    elif schedule == 'cosine':
        steps = T + 1
        x = torch.linspace(0, T, steps) / T
        ac = torch.cos((x + 0.008) / 1.008 * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = 1 - ac[1:] / ac[:-1]
        return torch.clip(betas, 0.0001, 0.9999)
    raise ValueError(f'Unknown schedule: {schedule}')


def precompute_diffusion_params(betas):
    alphas            = 1.0 - betas
    alphas_cumprod    = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    sqrt_ac           = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_ac = torch.sqrt(1.0 - alphas_cumprod)
    posterior_variance = (
        betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))
    posterior_log_var_clipped = torch.log(
        torch.cat([posterior_variance[1:2], posterior_variance[1:]]))
    posterior_mean_coef1 = (
        betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
    posterior_mean_coef2 = (
        (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))
    return dict(
        betas=betas, alphas=alphas,
        alphas_cumprod=alphas_cumprod,
        alphas_cumprod_prev=alphas_cumprod_prev,
        sqrt_alphas_cumprod=sqrt_ac,
        sqrt_one_minus_alphas_cumprod=sqrt_one_minus_ac,
        posterior_variance=posterior_variance,
        posterior_log_variance_clipped=posterior_log_var_clipped,
        posterior_mean_coef1=posterior_mean_coef1,
        posterior_mean_coef2=posterior_mean_coef2,
    )


# ------------------------------------------------------------------ #
#  U-Net building blocks                                               #
# ------------------------------------------------------------------ #

class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / (half - 1))
        args = t[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, dropout=0.1, groups=8):
        super().__init__()
        # Ensure groups divides channels
        g_in  = min(groups, in_ch)
        g_out = min(groups, out_ch)
        self.norm1     = nn.GroupNorm(g_in, in_ch)
        self.conv1     = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2     = nn.GroupNorm(g_out, out_ch)
        self.conv2     = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop      = nn.Dropout(dropout)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_ch * 2))
        self.res_conv  = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_proj(t_emb).chunk(2, dim=1)
        h = h * (scale[..., None, None] + 1) + shift[..., None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, channels, heads=8, groups=8):
        super().__init__()
        g = min(groups, channels)
        self.norm = nn.GroupNorm(g, channels)
        self.attn = nn.MultiheadAttention(channels, min(heads, channels), batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).view(B, C, H * W).transpose(1, 2)
        h, _ = self.attn(h, h, h)
        return x + h.transpose(1, 2).view(B, C, H, W)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


# ------------------------------------------------------------------ #
#  U-Net backbone                                                      #
# ------------------------------------------------------------------ #

class UNet(nn.Module):
    """
    Conditional U-Net for SR3.

    Input  : concat([x_t, y_lr]) → [B, 2*C, H, W]
    Output : predicted noise      → [B, C, H, W]
    """

    def __init__(self, in_channels=8, out_channels=4, base_channels=64,
                 channel_mults=(1, 2, 4, 8), attn_resolutions=(16,),
                 n_res_blocks=2, dropout=0.2, image_size=128):
        super().__init__()
        time_emb_dim = base_channels * 4
        self.time_embedding = nn.Sequential(
            SinusoidalPositionEmbedding(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        channels = [base_channels * m for m in channel_mults]
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # ---------- Encoder ----------
        self.down_blocks   = nn.ModuleList()
        self.down_samples  = nn.ModuleList()
        enc_ch_stack = []
        curr_ch  = base_channels
        curr_res = image_size

        for lvl, ch in enumerate(channels):
            for _ in range(n_res_blocks):
                res = ResidualBlock(curr_ch, ch, time_emb_dim, dropout)
                attn = SelfAttention(ch) if curr_res in attn_resolutions else nn.Identity()
                self.down_blocks.append(nn.ModuleList([res, attn]))
                enc_ch_stack.append(ch)
                curr_ch = ch
            if lvl != len(channels) - 1:
                self.down_samples.append(Downsample(curr_ch))
                enc_ch_stack.append(curr_ch)
                curr_res //= 2
            else:
                self.down_samples.append(nn.Identity())

        # ---------- Bottleneck ----------
        self.mid_block1 = ResidualBlock(curr_ch, curr_ch, time_emb_dim, dropout)
        self.mid_attn   = SelfAttention(curr_ch)
        self.mid_block2 = ResidualBlock(curr_ch, curr_ch, time_emb_dim, dropout)

        # ---------- Decoder ----------
        self.up_blocks  = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        self._channel_mults = channel_mults
        self._n_res_blocks  = n_res_blocks

        for lvl, ch in reversed(list(enumerate(channels))):
            for _ in range(n_res_blocks + 1):
                skip_ch = enc_ch_stack.pop()
                res  = ResidualBlock(curr_ch + skip_ch, ch, time_emb_dim, dropout)
                attn = SelfAttention(ch) if curr_res in attn_resolutions else nn.Identity()
                self.up_blocks.append(nn.ModuleList([res, attn]))
                curr_ch = ch
            if lvl != 0:
                self.up_samples.append(Upsample(curr_ch))
                curr_res *= 2
            else:
                self.up_samples.append(nn.Identity())

        g = min(8, curr_ch)
        self.output_norm = nn.GroupNorm(g, curr_ch)
        self.output_conv = nn.Conv2d(curr_ch, out_channels, 3, padding=1)

    def forward(self, x, y, t):
        inp   = torch.cat([x, y], dim=1)
        t_emb = self.time_embedding(t)

        h = self.input_conv(inp)
        skips = [h]

        # Encoder
        ds_iter  = iter(self.down_samples)
        blk_iter = iter(self.down_blocks)
        for lvl_idx in range(len(self._channel_mults)):
            for _ in range(self._n_res_blocks):
                res, attn = next(blk_iter)
                h = res(h, t_emb)
                if not isinstance(attn, nn.Identity):
                    h = attn(h)
                skips.append(h)
            down = next(ds_iter)
            h = down(h)
            if not isinstance(down, nn.Identity):
                skips.append(h)

        # Bottleneck
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        # Decoder
        us_iter  = iter(self.up_samples)
        blk_iter = iter(self.up_blocks)
        for _ in range(len(self._channel_mults)):
            for _ in range(self._n_res_blocks + 1):
                skip = skips.pop()
                h    = torch.cat([h, skip], dim=1)
                res, attn = next(blk_iter)
                h = res(h, t_emb)
                if not isinstance(attn, nn.Identity):
                    h = attn(h)
            h = next(us_iter)(h)

        return self.output_conv(F.silu(self.output_norm(h)))


# ------------------------------------------------------------------ #
#  SR3 wrapper                                                         #
# ------------------------------------------------------------------ #

class SR3(nn.Module):
    """
    SR3: Super-Resolution via Iterative Refinement.
    Wraps UNet with forward diffusion and ancestral sampling.
    """

    def __init__(self, unet, T=1000, beta_start=1e-4, beta_end=0.02,
                 schedule='linear'):
        super().__init__()
        self.unet = unet
        self.T    = T
        betas  = make_beta_schedule(T, beta_start, beta_end, schedule)
        params = precompute_diffusion_params(betas)
        for k, v in params.items():
            self.register_buffer(k, v)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sab = self._extract(self.sqrt_alphas_cumprod, t, x0)
        som = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0)
        return sab * x0 + som * noise, noise

    def compute_loss(self, hr, lr):
        B  = hr.shape[0]
        t  = torch.randint(0, self.T, (B,), device=hr.device).long()
        xt, noise = self.q_sample(hr, t)
        noise_pred = self.unet(xt, lr, t)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def sample(self, lr, n_steps=None, clip=True):
        self.unet.eval()
        B, C, H, W = lr.shape
        steps = n_steps or self.T
        step_size = max(1, self.T // steps)
        x = torch.randn(B, C, H, W, device=lr.device)

        for t_idx in reversed(range(0, self.T, step_size)):
            t_batch = torch.full((B,), t_idx, device=lr.device, dtype=torch.long)
            noise_pred = self.unet(x, lr, t_batch)

            alpha     = self._extract(self.alphas, t_batch, x)
            alpha_bar = self._extract(self.alphas_cumprod, t_batch, x)
            beta      = self._extract(self.betas, t_batch, x)

            x0_pred = (x - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
            if clip:
                x0_pred = x0_pred.clamp(-1, 1)

            posterior_mean = (
                self._extract(self.posterior_mean_coef1, t_batch, x) * x0_pred
                + self._extract(self.posterior_mean_coef2, t_batch, x) * x
            )
            if t_idx > 0:
                log_var = self._extract(self.posterior_log_variance_clipped, t_batch, x)
                x = posterior_mean + torch.exp(0.5 * log_var) * torch.randn_like(x)
            else:
                x = posterior_mean

        return x.clamp(-1, 1)

    @staticmethod
    def _extract(a, t, x):
        return a.gather(0, t).view(t.shape[0], *([1] * (x.ndim - 1)))


# ------------------------------------------------------------------ #
#  Factory function                                                    #
# ------------------------------------------------------------------ #

def build_sr3_model(n_bands=4, base_channels=64, channel_mults=(1, 2, 4, 8),
                    attn_resolutions=(16,), n_res_blocks=2, dropout=0.2,
                    image_size=128, T=1000, beta_start=1e-4, beta_end=0.02):
    """Instantiate SR3 model (call .to(device) after)."""
    unet = UNet(
        in_channels=n_bands * 2,
        out_channels=n_bands,
        base_channels=base_channels,
        channel_mults=channel_mults,
        attn_resolutions=attn_resolutions,
        n_res_blocks=n_res_blocks,
        dropout=dropout,
        image_size=image_size,
    )
    return SR3(unet, T=T, beta_start=beta_start, beta_end=beta_end)
