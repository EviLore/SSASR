"""Self-supervised and super-resolution losses for SSASR."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier_loss(
    pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3
) -> torch.Tensor:
    """Smooth L1 (Charbonnier) loss in [0, 1]-scaled pixel units."""
    diff = (pred - target) / 255.0
    return torch.sqrt(diff * diff + eps * eps).mean()


def downscale_cycle_loss(
    sr: torch.Tensor, lr: torch.Tensor
) -> torch.Tensor:
    """Pure self-supervised downscale consistency: bicubic_down(SR) == LR."""
    sr_down = F.interpolate(
        sr,
        size=lr.shape[-2:],
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    return F.l1_loss(sr_down / 255.0, lr / 255.0)


def fft_frequency_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """2D Fourier amplitude loss to preserve fine high-frequency structure."""
    pred_f = torch.fft.rfft2(pred / 255.0, norm="ortho")
    targ_f = torch.fft.rfft2(target / 255.0, norm="ortho")
    return F.l1_loss(torch.abs(pred_f), torch.abs(targ_f))


def compute_self_supervised_difficulty_map(lr: torch.Tensor) -> torch.Tensor:
    """Self-supervised local edge/texture complexity map computed purely from LR.

    No HR ground truth is used: computes multi-directional Sobel gradient energy
    on the LR luminance channel and normalizes per-sample to [0, 1].
    """
    with torch.no_grad():
        # ITU-R BT.601 luminance
        weights = lr.new_tensor([65.738, 129.057, 25.064]).view(1, 3, 1, 1) / 256.0
        y = (lr * weights).sum(dim=1, keepdim=True) / 255.0

        kx = lr.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(
            1, 1, 3, 3
        )
        ky = kx.transpose(2, 3)
        gx = F.conv2d(y, kx, padding=1)
        gy = F.conv2d(y, ky, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        # Robust per-image normalization to [0, 1] using 95th percentile
        b = mag.shape[0]
        flat = mag.view(b, -1)
        q95 = torch.quantile(flat, 0.95, dim=1, keepdim=True).view(b, 1, 1, 1)
        diff_map = (mag / (q95 + 1e-6)).clamp(0.0, 1.0)
        return diff_map


def spatial_tv_loss(attn: torch.Tensor) -> torch.Tensor:
    """Total variation smoothness regularizer for spatial attention maps."""
    dh = torch.abs(attn[..., :, 1:] - attn[..., :, :-1]).mean()
    dv = torch.abs(attn[..., 1:, :] - attn[..., :-1, :]).mean()
    return dh + dv


def _gaussian_window_1d(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    return g / g.sum()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Differentiable 1 - SSIM loss on ITU-R BT.601 luminance channel."""
    w_rgb = pred.new_tensor([65.738, 129.057, 25.064]).view(1, 3, 1, 1) / 256.0
    x = (pred * w_rgb).sum(dim=1, keepdim=True) / 255.0
    y = (target * w_rgb).sum(dim=1, keepdim=True) / 255.0

    g1d = _gaussian_window_1d(window_size, sigma, pred.device, pred.dtype)
    window = (g1d[:, None] @ g1d[None, :]).view(1, 1, window_size, window_size)
    pad = window_size // 2

    mu_x = F.conv2d(x, window, padding=pad)
    mu_y = F.conv2d(y, window, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = (F.conv2d(x * x, window, padding=pad) - mu_x2).clamp(min=0.0)
    sig_y2 = (F.conv2d(y * y, window, padding=pad) - mu_y2).clamp(min=0.0)
    sig_xy = F.conv2d(x * y, window, padding=pad) - mu_xy

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    )
    return 1.0 - ssim_map.mean()


def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sobel edge-gradient L1 loss to preserve fine textures and sharp edges."""
    p = pred / 255.0
    t = target / 255.0
    dh = F.l1_loss(p[..., :, 1:] - p[..., :, :-1], t[..., :, 1:] - t[..., :, :-1])
    dv = F.l1_loss(p[..., 1:, :] - p[..., :-1, :], t[..., 1:, :] - t[..., :-1, :])
    return 0.5 * (dh + dv)


class SSASRLoss(nn.Module):
    """Combined SR + Structural + Self-Supervised Attention loss."""

    def __init__(
        self,
        w_charb: float = 1.0,
        w_mse: float = 0.5,
        w_ssim: float = 0.15,
        w_grad: float = 0.05,
        w_cycle: float = 0.05,
        w_fft: float = 0.0,
        w_attn_align: float = 0.01,
        w_attn_tv: float = 0.002,
    ) -> None:
        super().__init__()
        self.w_charb = w_charb
        self.w_mse = w_mse
        self.w_ssim = w_ssim
        self.w_grad = w_grad
        self.w_cycle = w_cycle
        self.w_fft = w_fft
        self.w_attn_align = w_attn_align
        self.w_attn_tv = w_attn_tv

    def forward(
        self,
        sr: torch.Tensor,
        hr: torch.Tensor,
        lr: torch.Tensor,
        attention_map: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_charb = charbonnier_loss(sr, hr)
        l_mse = (
            F.mse_loss(sr / 255.0, hr / 255.0)
            if self.w_mse > 0
            else sr.new_tensor(0.0)
        )
        l_ssim = ssim_loss(sr, hr) if self.w_ssim > 0 else sr.new_tensor(0.0)
        l_grad = gradient_loss(sr, hr) if self.w_grad > 0 else sr.new_tensor(0.0)
        l_cycle = downscale_cycle_loss(sr, lr) if self.w_cycle > 0 else sr.new_tensor(0.0)
        l_fft = fft_frequency_loss(sr, hr) if self.w_fft > 0 else sr.new_tensor(0.0)

        if self.w_attn_align > 0:
            diff_target = compute_self_supervised_difficulty_map(lr)
            attn_norm = attention_map.clamp(0.0, 1.0)
            l_align = F.l1_loss(attn_norm, diff_target)
        else:
            l_align = sr.new_tensor(0.0)

        l_tv = spatial_tv_loss(attention_map) if self.w_attn_tv > 0 else sr.new_tensor(0.0)

        total = (
            self.w_charb * l_charb
            + self.w_mse * l_mse
            + self.w_ssim * l_ssim
            + self.w_grad * l_grad
            + self.w_cycle * l_cycle
            + self.w_fft * l_fft
            + self.w_attn_align * l_align
            + self.w_attn_tv * l_tv
        )
        metrics = {
            "total": float(total.item()),
            "charb": float(l_charb.item()),
            "mse": float(l_mse.item()),
            "ssim_l": float(l_ssim.item()),
            "grad": float(l_grad.item()),
            "cycle": float(l_cycle.item()),
            "fft": float(l_fft.item()),
            "attn_align": float(l_align.item()),
            "attn_tv": float(l_tv.item()),
        }
        return total, metrics
