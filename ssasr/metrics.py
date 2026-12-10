"""Standard SR evaluation metrics (Y-channel PSNR & SSIM) and statistical tests.

Matches the official ECCV 2018 RCAN / BasicSR / MATLAB evaluation protocol:
- Quantize SR output to [0, 255] uint8 rounding
- Convert RGB to Y luminance via ITU-R BT.601 coefficients
- Shave `scale` border pixels on each side
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats
from scipy.ndimage import gaussian_filter


def quantize(img: torch.Tensor, rgb_range: float = 255.0) -> torch.Tensor:
    pixel_range = 255.0 / rgb_range
    return img.mul(pixel_range).clamp(0.0, 255.0).round().div(pixel_range)


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """Convert HxWx3 float array in [0, 255] to ITU-R BT.601 Y channel."""
    return (
        16.0
        + (65.738 * img[..., 0] + 129.057 * img[..., 1] + 25.064 * img[..., 2]) / 256.0
    )


def _to_hwc_numpy(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        arr = t.detach().cpu().float()
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = arr.permute(1, 2, 0)
        return arr.numpy()
    return np.asarray(t, dtype=np.float32)


def calc_psnr(
    sr: torch.Tensor | np.ndarray,
    hr: torch.Tensor | np.ndarray,
    scale: int = 4,
    rgb_range: float = 255.0,
    y_channel: bool = True,
) -> float:
    """Compute official Y-channel (or RGB) PSNR with `scale`-pixel border shave."""
    sr_np = np.clip(np.round(_to_hwc_numpy(sr)), 0.0, rgb_range).astype(np.float64)
    hr_np = _to_hwc_numpy(hr).astype(np.float64)

    if y_channel and sr_np.ndim == 3 and sr_np.shape[2] == 3:
        sr_eval = rgb_to_y(sr_np)
        hr_eval = rgb_to_y(hr_np)
    else:
        sr_eval = sr_np
        hr_eval = hr_np

    if scale > 0:
        sr_eval = sr_eval[scale:-scale, scale:-scale]
        hr_eval = hr_eval[scale:-scale, scale:-scale]

    mse = np.mean((sr_eval - hr_eval) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * math.log10((rgb_range**2) / mse))


def calc_ssim(
    sr: torch.Tensor | np.ndarray,
    hr: torch.Tensor | np.ndarray,
    scale: int = 4,
    rgb_range: float = 255.0,
    y_channel: bool = True,
) -> float:
    """Compute standard Wang et al. (2004) SSIM on Y channel with border shave."""
    sr_np = np.clip(np.round(_to_hwc_numpy(sr)), 0.0, rgb_range).astype(np.float64)
    hr_np = _to_hwc_numpy(hr).astype(np.float64)

    if y_channel and sr_np.ndim == 3 and sr_np.shape[2] == 3:
        img1 = rgb_to_y(sr_np)
        img2 = rgb_to_y(hr_np)
    else:
        img1 = sr_np
        img2 = hr_np

    if scale > 0:
        img1 = img1[scale:-scale, scale:-scale]
        img2 = img2[scale:-scale, scale:-scale]

    c1 = (0.01 * rgb_range) ** 2
    c2 = (0.03 * rgb_range) ** 2

    # 11x11 Gaussian window, sigma=1.5, valid region (matches MATLAB/BasicSR)
    def _ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
        mu1 = gaussian_filter(a, sigma=1.5, truncate=3.5)[5:-5, 5:-5]
        mu2 = gaussian_filter(b, sigma=1.5, truncate=3.5)[5:-5, 5:-5]
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = gaussian_filter(a * a, sigma=1.5, truncate=3.5)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = gaussian_filter(b * b, sigma=1.5, truncate=3.5)[5:-5, 5:-5] - mu2_sq
        sigma12 = gaussian_filter(a * b, sigma=1.5, truncate=3.5)[5:-5, 5:-5] - mu1_mu2

        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        return float(np.mean(num / den))

    if img1.ndim == 2:
        return _ssim_2d(img1, img2)
    return float(np.mean([_ssim_2d(img1[..., c], img2[..., c]) for c in range(img1.shape[2])]))


@dataclass
class PairedStats:
    n: int
    mean_base: float
    mean_method: float
    mean_diff: float
    std_diff: float
    ci95_low: float
    ci95_high: float
    wins: int
    t_stat: float
    p_value_ttest: float
    p_value_wilcoxon: float


def paired_significance(
    base_scores: list[float], method_scores: list[float]
) -> PairedStats:
    """Compute paired t-test, Wilcoxon signed-rank test, and 95% CI."""
    base = np.asarray(base_scores, dtype=np.float64)
    meth = np.asarray(method_scores, dtype=np.float64)
    diff = meth - base
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = std_diff / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0

    t_stat, p_ttest = stats.ttest_rel(meth, base) if n > 1 else (0.0, 1.0)
    try:
        _, p_wilc = stats.wilcoxon(diff) if n > 1 and np.any(diff != 0) else (0.0, 1.0)
    except ValueError:
        p_wilc = 1.0

    return PairedStats(
        n=n,
        mean_base=float(np.mean(base)),
        mean_method=float(np.mean(meth)),
        mean_diff=mean_diff,
        std_diff=std_diff,
        ci95_low=mean_diff - t_crit * se,
        ci95_high=mean_diff + t_crit * se,
        wins=int(np.sum(diff > 0)),
        t_stat=float(t_stat),
        p_value_ttest=float(p_ttest),
        p_value_wilcoxon=float(p_wilc),
    )
