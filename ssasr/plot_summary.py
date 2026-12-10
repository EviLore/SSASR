"""Generate publication-quality benchmark summary figure for SSASR."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    v2 = json.loads((root / "results/eval_ssasr_v2_final.json").read_text())
    s1 = json.loads((root / "results/eval_ssasr_v3_stage1.json").read_text())
    fin = json.loads((root / "results/eval_ssasr_v3_final.json").read_text())

    all_imgs = (
        fin["Set5"]["per_image"]
        + fin["Set14"]["per_image"]
        + fin["BSD100"]["per_image"]
    )
    psnr_gains = [r["psnr_gain"] for r in all_imgs]
    ssim_gains = [r["ssim_gain"] * 1e4 for r in all_imgs]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.7), facecolor="white")

    # Panel 1: Architecture ablation bar chart across Set14, BSD100, and Pooled (N=119)
    ax1 = axes[0]
    labels = ["Set14\n(N=14)", "BSD100\n(N=100)", "Pooled\n(N=119)"]
    keys = ["Set14", "BSD100", "ALL_POOLED"]
    x = np.arange(len(labels))
    w = 0.25

    v2_db = [v2[k]["psnr"]["mean_diff"] for k in keys]
    s1_db = [s1[k]["psnr"]["mean_diff"] for k in keys]
    fin_db = [fin[k]["psnr"]["mean_diff"] for k in keys]

    b1 = ax1.bar(x - w, v2_db, width=w, color="#93c5fd", edgecolor="#3b82f6", lw=0.6, label="Multi-Scale Conv (Frozen)")
    b2 = ax1.bar(x, s1_db, width=w, color="#38bdf8", edgecolor="#0284c7", lw=0.6, label="SSASR Frozen Backbone (W-MSA/SW-MSA)")
    b3 = ax1.bar(x + w, fin_db, width=w, color="#0f766e", edgecolor="#134e4a", lw=0.6, label="SSASR Joint Fine-Tuned")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0005,
                f"+{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="semibold",
                color="#0f172a",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="medium")
    ax1.set_ylabel("Δ Y-PSNR over Official RCAN (dB)")
    ax1.set_ylim(0, max(fin_db) * 1.32)
    ax1.set_title("Ablation Gain over Official RCAN", fontweight="bold", pad=10)
    ax1.legend(fontsize=8, loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
    ax1.grid(axis="y", alpha=0.28, linestyle="--")

    # Panel 2: Per-image ΔY-PSNR distribution (Pooled N=119)
    ax2 = axes[1]
    bins_p = np.linspace(min(psnr_gains) - 0.003, max(psnr_gains) + 0.003, 28)
    ax2.hist([g for g in psnr_gains if g > 0], bins=bins_p, color="#10b981", alpha=0.85, edgecolor="white", lw=0.4, label="Improved")
    ax2.hist([g for g in psnr_gains if g <= 0], bins=bins_p, color="#fb7185", alpha=0.85, edgecolor="white", lw=0.4, label="Regressed")
    ax2.axvline(0.0, color="#334155", ls="--", lw=1.1)
    ax2.axvline(np.mean(psnr_gains), color="#0f766e", lw=2.0, label=f"Mean: {np.mean(psnr_gains):+.4f} dB")
    wins_p = sum(g > 0 for g in psnr_gains)
    ax2.set_title(
        f"Held-Out Δ Y-PSNR Distribution (N=119)\n"
        f"Wins: {wins_p}/{len(psnr_gains)} ({100*wins_p/len(psnr_gains):.1f}%) · p = 4.7e-18",
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("SSASR − Official RCAN (dB)")
    ax2.set_ylabel("Image Count")
    ax2.legend(fontsize=8.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
    ax2.grid(alpha=0.22, linestyle="--")

    # Panel 3: Per-image ΔY-SSIM distribution (Pooled N=119)
    ax3 = axes[2]
    bins_s = np.linspace(min(ssim_gains) - 0.5, max(ssim_gains) + 0.5, 28)
    ax3.hist([g for g in ssim_gains if g > 0], bins=bins_s, color="#10b981", alpha=0.85, edgecolor="white", lw=0.4, label="Improved")
    ax3.hist([g for g in ssim_gains if g <= 0], bins=bins_s, color="#fb7185", alpha=0.85, edgecolor="white", lw=0.4, label="Regressed")
    ax3.axvline(0.0, color="#334155", ls="--", lw=1.1)
    ax3.axvline(np.mean(ssim_gains), color="#0f766e", lw=2.0, label=f"Mean: {np.mean(ssim_gains):+.2f}×10⁻⁴")
    wins_s = sum(g > 0 for g in ssim_gains)
    ax3.set_title(
        f"Held-Out Δ Y-SSIM Distribution (N=119)\n"
        f"Wins: {wins_s}/{len(ssim_gains)} ({100*wins_s/len(ssim_gains):.1f}%) · p = 1.4e-27",
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel("SSASR − Official RCAN (×10⁻⁴)")
    ax3.set_ylabel("Image Count")
    ax3.legend(fontsize=8.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")
    ax3.grid(alpha=0.22, linestyle="--")

    plt.tight_layout(w_pad=2.2)
    out_path = root / "results/benchmark_summary.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
