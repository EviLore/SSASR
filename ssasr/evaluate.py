"""End-to-end benchmark evaluation, statistical testing, and visual comparison."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ssasr.data import PairedSRDataset, discover_benchmark_pairs
from ssasr.metrics import calc_psnr, calc_ssim, paired_significance
from ssasr.models import (
    AttentionAugmentedRCAN,
    LegacySelfSupervisedAttention,
    MultiScaleSelfSupervisedAttention,
    SSASRv3Attention,
    load_rcan,
)
from ssasr.train import get_device


def load_ssasr_checkpoint(
    rcan_weights: str | Path,
    ckpt_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, AttentionAugmentedRCAN, dict]:
    # Always keep a pure unmodified official RCAN baseline for apples-to-apples comparison
    base_rcan = load_rcan(rcan_weights, scale=4, device=device, tap_groups=(3, 6))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = ckpt.get("arch", "v2")

    # If Stage-2 fine-tuned any RCAN suffix/tail weights, load into a separate RCAN copy
    has_unfrozen = bool(ckpt.get("rcan_unfrozen_state_dict"))
    model_rcan = (
        load_rcan(rcan_weights, scale=4, device=device, tap_groups=(3, 6))
        if has_unfrozen
        else base_rcan
    )
    if has_unfrozen:
        model_rcan.load_unfrozen_state_dict(ckpt["rcan_unfrozen_state_dict"])

    if arch == "v3":
        attn_net = SSASRv3Attention(
            in_channels=64,
            num_levels=4,
            hidden_channels=ckpt.get("hidden_channels", 96),
            window_size=ckpt.get("window_size", 8),
            num_heads=ckpt.get("num_heads", 4),
            use_hr_refiner=ckpt.get("use_hr_refiner", True),
            hr_channels=ckpt.get("hr_channels", 24),
            lr_ctx_channels=ckpt.get("lr_ctx_channels", 16),
        )
    elif arch == "v2":
        attn_net = MultiScaleSelfSupervisedAttention(
            in_channels=64,
            num_levels=4,
            num_refine_blocks=ckpt.get("num_refine_blocks", 4),
            hidden_channels=ckpt.get("hidden_channels", 64),
            use_hr_refiner=ckpt.get("use_hr_refiner", True),
            hr_channels=ckpt.get("hr_channels", 16),
        )
    elif arch == "v1":
        attn_net = LegacySelfSupervisedAttention(in_channels=64)
    else:
        raise ValueError(f"Unknown arch in checkpoint: {arch}")

    attn_net.load_state_dict(ckpt["attention_state_dict"], strict=True)
    model = AttentionAugmentedRCAN(model_rcan, attention_net=attn_net, freeze_base=True).to(device)
    model.eval()
    return base_rcan, model, ckpt


def _to_uint8_hwc(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float()
    if arr.ndim == 4:
        arr = arr[0]
    arr = arr.permute(1, 2, 0).numpy()
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def save_visual_comparison(
    save_path: Path,
    lr: torch.Tensor,
    base_sr: torch.Tensor,
    att_sr: torch.Tensor,
    hr: torch.Tensor,
    attn_map: torch.Tensor,
    title: str,
    base_psnr: float,
    att_psnr: float,
    base_ssim: float,
    att_ssim: float,
) -> None:
    """Save 5-panel visual comparison including magnified residual error map & attention."""
    lr_img = _to_uint8_hwc(lr)
    base_img = _to_uint8_hwc(base_sr)
    att_img = _to_uint8_hwc(att_sr)
    hr_img = _to_uint8_hwc(hr)
    attn_np = attn_map[0, 0].detach().cpu().numpy()

    # Error reduction map: positive (green/bright) where SSASR beats RCAN
    err_base = np.abs(base_img.astype(np.float32) - hr_img.astype(np.float32)).mean(axis=2)
    err_att = np.abs(att_img.astype(np.float32) - hr_img.astype(np.float32)).mean(axis=2)
    err_gain = err_base - err_att
    vmax = max(float(np.percentile(np.abs(err_gain), 99)), 1.0)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    axes[0].imshow(lr_img)
    axes[0].set_title(f"{title}\nLR Input ({lr_img.shape[1]}x{lr_img.shape[0]})")
    axes[0].axis("off")

    axes[1].imshow(base_img)
    axes[1].set_title(f"Official RCAN (x4)\nPSNR: {base_psnr:.2f} dB | SSIM: {base_ssim:.4f}")
    axes[1].axis("off")

    axes[2].imshow(att_img)
    axes[2].set_title(
        f"SSASR (x4)\nPSNR: {att_psnr:.2f} dB ({att_psnr-base_psnr:+.2f})\n"
        f"SSIM: {att_ssim:.4f} ({att_ssim-base_ssim:+.4f})"
    )
    axes[2].axis("off")

    im_a = axes[3].imshow(attn_np, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[3].set_title(
        f"Learned Spatial Attention\nmean={attn_np.mean():.3f}, std={attn_np.std():.3f}"
    )
    axes[3].axis("off")
    fig.colorbar(im_a, ax=axes[3], fraction=0.046, pad=0.04)

    im_e = axes[4].imshow(err_gain, cmap="RdYlGn", vmin=-vmax, vmax=vmax)
    axes[4].set_title("Error Reduction\n(Green = SSASR Closer to HR)")
    axes[4].axis("off")
    fig.colorbar(im_e, ax=axes[4], fraction=0.046, pad=0.04)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate_benchmarks(args: argparse.Namespace) -> dict:
    device = get_device(args.device)
    base_rcan, model, ckpt = load_ssasr_checkpoint(args.rcan_weights, args.checkpoint, device)
    print(f"Evaluating checkpoint: {args.checkpoint} (arch={ckpt.get('arch', 'v2')}) on {device}")

    all_results: dict[str, dict] = {}
    all_base_psnr: list[float] = []
    all_att_psnr: list[float] = []
    all_base_ssim: list[float] = []
    all_att_ssim: list[float] = []

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for bench_name in args.benchmarks:
        bench_dir = Path(args.benchmarks_root) / bench_name
        ds = PairedSRDataset(discover_benchmark_pairs(bench_dir, scale=4), scale=4)

        per_image = []
        base_psnrs, att_psnrs = [], []
        base_ssims, att_ssims = [], []

        for idx in range(len(ds)):
            lr, hr, img_name = ds[idx]
            lr_b = lr.unsqueeze(0).to(device)

            base_sr = base_rcan(lr_b)
            att_sr, attn_map, _ = model(lr_b)

            b_psnr = calc_psnr(base_sr, hr, scale=4)
            a_psnr = calc_psnr(att_sr, hr, scale=4)
            b_ssim = calc_ssim(base_sr, hr, scale=4)
            a_ssim = calc_ssim(att_sr, hr, scale=4)

            base_psnrs.append(b_psnr)
            att_psnrs.append(a_psnr)
            base_ssims.append(b_ssim)
            att_ssims.append(a_ssim)

            per_image.append(
                {
                    "name": img_name,
                    "base_psnr": b_psnr,
                    "ssasr_psnr": a_psnr,
                    "psnr_gain": a_psnr - b_psnr,
                    "base_ssim": b_ssim,
                    "ssasr_ssim": a_ssim,
                    "ssim_gain": a_ssim - b_ssim,
                    "attn_mean": float(attn_map.mean().item()),
                    "attn_std": float(attn_map.std().item()),
                }
            )

            if args.save_visuals and bench_name in ("Set5", "Set14") and idx < 3:
                save_visual_comparison(
                    out_dir / "visuals" / f"{bench_name}_{img_name}.png",
                    lr=lr,
                    base_sr=base_sr,
                    att_sr=att_sr,
                    hr=hr,
                    attn_map=attn_map,
                    title=f"{bench_name} / {img_name}",
                    base_psnr=b_psnr,
                    att_psnr=a_psnr,
                    base_ssim=b_ssim,
                    att_ssim=a_ssim,
                )

        psnr_stats = paired_significance(base_psnrs, att_psnrs)
        ssim_stats = paired_significance(base_ssims, att_ssims)
        all_base_psnr.extend(base_psnrs)
        all_att_psnr.extend(att_psnrs)
        all_base_ssim.extend(base_ssims)
        all_att_ssim.extend(att_ssims)

        all_results[bench_name] = {
            "psnr": asdict(psnr_stats),
            "ssim": asdict(ssim_stats),
            "per_image": per_image,
        }

        print(
            f"\n[{bench_name} (N={psnr_stats.n})]\n"
            f"  Y-PSNR: RCAN={psnr_stats.mean_base:.4f} dB -> SSASR={psnr_stats.mean_method:.4f} dB "
            f"({psnr_stats.mean_diff:+.4f} dB, 95% CI [{psnr_stats.ci95_low:+.4f}, {psnr_stats.ci95_high:+.4f}], "
            f"wins={psnr_stats.wins}/{psnr_stats.n}, t={psnr_stats.t_stat:.3f}, "
            f"p_ttest={psnr_stats.p_value_ttest:.2e}, p_wilc={psnr_stats.p_value_wilcoxon:.2e})\n"
            f"  Y-SSIM: RCAN={ssim_stats.mean_base:.4f} -> SSASR={ssim_stats.mean_method:.4f} "
            f"({ssim_stats.mean_diff:+.5f}, wins={ssim_stats.wins}/{ssim_stats.n}, "
            f"p_ttest={ssim_stats.p_value_ttest:.2e})"
        )

    pooled_psnr = paired_significance(all_base_psnr, all_att_psnr)
    pooled_ssim = paired_significance(all_base_ssim, all_att_ssim)
    all_results["ALL_POOLED"] = {
        "psnr": asdict(pooled_psnr),
        "ssim": asdict(pooled_ssim),
    }
    print(
        f"\n[POOLED ALL BENCHMARKS (N={pooled_psnr.n})]\n"
        f"  Y-PSNR: RCAN={pooled_psnr.mean_base:.4f} dB -> SSASR={pooled_psnr.mean_method:.4f} dB "
        f"({pooled_psnr.mean_diff:+.4f} dB, wins={pooled_psnr.wins}/{pooled_psnr.n}, "
        f"p_ttest={pooled_psnr.p_value_ttest:.2e}, p_wilc={pooled_psnr.p_value_wilcoxon:.2e})\n"
        f"  Y-SSIM: RCAN={pooled_ssim.mean_base:.4f} -> SSASR={pooled_ssim.mean_method:.4f} "
        f"({pooled_ssim.mean_diff:+.5f}, wins={pooled_ssim.wins}/{pooled_ssim.n}, "
        f"p_ttest={pooled_ssim.p_value_ttest:.2e})"
    )

    out_json = out_dir / f"{args.report_name}.json"
    out_json.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved evaluation report to {out_json}")
    return all_results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate SSASR vs official RCAN on benchmarks.")
    p.add_argument("--rcan-weights", type=str, default="weights/RCAN_BIX4.pt")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--benchmarks-root", type=str, default="data/benchmarks")
    p.add_argument("--benchmarks", nargs="+", default=["Set5", "Set14", "BSD100"])
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--report-name", type=str, default="eval_ssasr_v2")
    p.add_argument("--save-visuals", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    return p


if __name__ == "__main__":
    evaluate_benchmarks(build_parser().parse_args())
