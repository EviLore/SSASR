"""Generate summary plots comparing SSASR v2.1, v3 Stage-1, and v3 Final on benchmarks."""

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
    v3_s1 = json.loads((root / "results/eval_ssasr_v3_stage1.json").read_text())
    v3_fin = json.loads((root / "results/eval_ssasr_v3_final.json").read_text())

    bsd_imgs = v3_fin["BSD100"]["per_image"]
    set14_imgs = v3_fin["Set14"]["per_image"]
    psnr_gains = [r["psnr_gain"] for r in bsd_imgs] + [r["psnr_gain"] for r in set14_imgs]
    ssim_gains = [r["ssim_gain"] * 1e4 for r in bsd_imgs] + [r["ssim_gain"] * 1e4 for r in set14_imgs]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.6))

    # Panel 1: Model progression bar chart across Set14, BSD100, and Pooled (N=119)
    ax1 = axes[0]
    labels = ["Set14\n(N=14)", "BSD100\n(N=100)", "Pooled\n(N=119)"]
    keys = ["Set14", "BSD100", "ALL_POOLED"]
    x = np.arange(len(labels))
    w = 0.25

    v2_db = [v2[k]["psnr"]["mean_diff"] for k in keys]
    s1_db = [v3_s1[k]["psnr"]["mean_diff"] for k in keys]
    fin_db = [v3_fin[k]["psnr"]["mean_diff"] for k in keys]

    b1 = ax1.bar(x - w, v2_db, width=w, color="#6baed6", label="v2.1 (Frozen, 90 imgs)")
    b2 = ax1.bar(x, s1_db, width=w, color="#3182bd", label="v3 Stage-1 (Frozen + SW-MSA)")
    b3 = ax1.bar(x + w, fin_db, width=w, color="#08519c", label="v3 Final (Stage-2 Joint)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0005,
                f"+{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Δ Y-PSNR over Official RCAN (dB)")
    ax1.set_ylim(0, max(fin_db) * 1.25)
    ax1.set_title("Progression Across SSASR Versions")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Per-image ΔY-PSNR distribution (v3 Final, Set14 + BSD100, N=114)
    ax2 = axes[1]
    bins_p = np.linspace(min(psnr_gains) - 0.003, max(psnr_gains) + 0.003, 28)
    ax2.hist([g for g in psnr_gains if g > 0], bins=bins_p, color="#2ca02c", alpha=0.8, label="Improved")
    ax2.hist([g for g in psnr_gains if g <= 0], bins=bins_p, color="#d62728", alpha=0.75, label="Regressed")
    ax2.axvline(0.0, color="black", ls="--", lw=1.2)
    ax2.axvline(np.mean(psnr_gains), color="#08519c", lw=2, label=f"Mean: {np.mean(psnr_gains):+.4f} dB")
    wins_p = sum(g > 0 for g in psnr_gains)
    ax2.set_title(
        f"SSASR v3 Final: Held-Out Δ Y-PSNR (Set14+BSD100)\n"
        f"Wins: {wins_p}/{len(psnr_gains)} ({100*wins_p/len(psnr_gains):.1f}%)"
    )
    ax2.set_xlabel("SSASR v3 Final − Official RCAN (dB)")
    ax2.set_ylabel("Image Count")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    # Panel 3: Per-image ΔY-SSIM distribution (v3 Final, Set14 + BSD100, N=114)
    ax3 = axes[2]
    bins_s = np.linspace(min(ssim_gains) - 0.5, max(ssim_gains) + 0.5, 28)
    ax3.hist([g for g in ssim_gains if g > 0], bins=bins_s, color="#2ca02c", alpha=0.8, label="Improved")
    ax3.hist([g for g in ssim_gains if g <= 0], bins=bins_s, color="#d62728", alpha=0.75, label="Regressed")
    ax3.axvline(0.0, color="black", ls="--", lw=1.2)
    ax3.axvline(np.mean(ssim_gains), color="#08519c", lw=2, label=f"Mean: {np.mean(ssim_gains):+.2f}×10⁻⁴")
    wins_s = sum(g > 0 for g in ssim_gains)
    ax3.set_title(
        f"SSASR v3 Final: Held-Out Δ Y-SSIM (Set14+BSD100)\n"
        f"Wins: {wins_s}/{len(ssim_gains)} ({100*wins_s/len(ssim_gains):.1f}%)"
    )
    ax3.set_xlabel("SSASR v3 Final − Official RCAN (×10⁻⁴)")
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
