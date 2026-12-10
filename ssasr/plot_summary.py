"""Generate summary plots for SSASR training curves and held-out benchmark gains."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    hist = json.loads((root / "checkpoints/ssasr_v2_final_history.json").read_text())
    eval_data = json.loads((root / "results/eval_ssasr_v2_final.json").read_text())

    epochs = [h["epoch"] for h in hist]
    val_gain_db = [h["val_gain_db"] for h in hist]
    val_gain_ssim = [h["val_gain_ssim"] * 1e4 for h in hist]  # in 1e-4 units

    bsd_imgs = eval_data["BSD100"]["per_image"]
    set14_imgs = eval_data["Set14"]["per_image"]
    psnr_gains = [r["psnr_gain"] for r in bsd_imgs] + [r["psnr_gain"] for r in set14_imgs]
    ssim_gains = [r["ssim_gain"] * 1e4 for r in bsd_imgs] + [r["ssim_gain"] * 1e4 for r in set14_imgs]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))

    # Panel 1: Validation PSNR & SSIM progression on DIV2K val
    ax1 = axes[0]
    l1 = ax1.plot(epochs, val_gain_db, color="#1f77b4", marker="o", ms=3.5, lw=2, label="Δ Y-PSNR (dB)")
    ax1.axhline(0.0, color="gray", ls="--", lw=1)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Δ Y-PSNR (dB)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_title("DIV2K Val Progression (Frozen RCAN)")
    ax1.grid(alpha=0.25)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(epochs, val_gain_ssim, color="#2ca02c", marker="s", ms=3.5, lw=2, label="Δ Y-SSIM (×10⁻⁴)")
    ax1_r.set_ylabel("Validation Δ Y-SSIM (×10⁻⁴)", color="#2ca02c")
    ax1_r.tick_params(axis="y", labelcolor="#2ca02c")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8.5)

    # Panel 2: Per-image ΔY-PSNR distribution across Set14 + BSD100 (N=114)
    ax2 = axes[1]
    bins_p = np.linspace(min(psnr_gains) - 0.002, max(psnr_gains) + 0.002, 26)
    ax2.hist([g for g in psnr_gains if g > 0], bins=bins_p, color="#2ca02c", alpha=0.8, label="Improved")
    ax2.hist([g for g in psnr_gains if g <= 0], bins=bins_p, color="#d62728", alpha=0.75, label="Regressed")
    ax2.axvline(0.0, color="black", ls="--", lw=1.2)
    ax2.axvline(np.mean(psnr_gains), color="#1f77b4", lw=2, label=f"Mean: {np.mean(psnr_gains):+.4f} dB")
    wins_p = sum(g > 0 for g in psnr_gains)
    ax2.set_title(f"Held-Out Δ Y-PSNR (Set14+BSD100)\nWins: {wins_p}/{len(psnr_gains)} ({100*wins_p/len(psnr_gains):.1f}%)")
    ax2.set_xlabel("SSASR v2.1 − Official RCAN (dB)")
    ax2.set_ylabel("Image Count")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    # Panel 3: Per-image ΔY-SSIM distribution across Set14 + BSD100 (N=114)
    ax3 = axes[2]
    bins_s = np.linspace(min(ssim_gains) - 0.5, max(ssim_gains) + 0.5, 26)
    ax3.hist([g for g in ssim_gains if g > 0], bins=bins_s, color="#2ca02c", alpha=0.8, label="Improved")
    ax3.hist([g for g in ssim_gains if g <= 0], bins=bins_s, color="#d62728", alpha=0.75, label="Regressed")
    ax3.axvline(0.0, color="black", ls="--", lw=1.2)
    ax3.axvline(np.mean(ssim_gains), color="#1f77b4", lw=2, label=f"Mean: {np.mean(ssim_gains):+.2f}×10⁻⁴")
    wins_s = sum(g > 0 for g in ssim_gains)
    ax3.set_title(f"Held-Out Δ Y-SSIM (Set14+BSD100)\nWins: {wins_s}/{len(ssim_gains)} ({100*wins_s/len(ssim_gains):.1f}%)")
    ax3.set_xlabel("SSASR v2.1 − Official RCAN (×10⁻⁴)")
    ax3.set_ylabel("Image Count")
    ax3.legend(fontsize=8.5)
    ax3.grid(alpha=0.25)

    plt.tight_layout()
    out_path = root / "results/benchmark_summary.png"
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
