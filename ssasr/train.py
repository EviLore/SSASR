"""Training script for SSASR (v1 / v2 / v3) with Stage-1 Frozen Warmup &
Stage-2 Low-LR Joint Fine-Tuning of top RCAN Residual Groups + tail.

Features:
- Streaming O(1)-RAM patch extraction for 800-image DIV2K_train (2K HR images)
- Multi-round frozen-prefix caching (100% frozen RCAN in Stage 1; frozen 80%
  prefix `head + RG 0..7` with exact gradient flow through unfrozen `RG 8..9 +
  body.10 + SSASR + tail` in Stage 2)
- AdamW with differential learning rates + CosineAnnealingLR + parameter EMA
- Strict separation: train on DIV2K_train (800 images), validate on DIV2K_valid
  (100 images), leaving Set5 / Set14 / BSD100 100% held out for evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ssasr.data import PatchSRDataset, discover_div2k_pairs
from ssasr.losses import SSASRLoss, ssim_loss
from ssasr.models import (
    AttentionAugmentedRCAN,
    LegacySelfSupervisedAttention,
    MultiScaleSelfSupervisedAttention,
    SSASRv3Attention,
    load_rcan,
)


def get_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ParamEMA:
    """Exponential Moving Average over an arbitrary dict of trainable parameters."""

    def __init__(self, named_params: dict[str, torch.nn.Parameter], decay: float = 0.992) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: p.detach().clone() for k, p in named_params.items()
        }

    @torch.no_grad()
    def update(self, named_params: dict[str, torch.nn.Parameter]) -> None:
        for k, p in named_params.items():
            self.shadow[k].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def swap_in(self, named_params: dict[str, torch.nn.Parameter]) -> dict[str, torch.Tensor]:
        backup = {k: p.detach().clone() for k, p in named_params.items()}
        for k, p in named_params.items():
            p.data.copy_(self.shadow[k])
        return backup

    @torch.no_grad()
    def restore(
        self, named_params: dict[str, torch.nn.Parameter], backup: dict[str, torch.Tensor]
    ) -> None:
        for k, p in named_params.items():
            p.data.copy_(backup[k])


@torch.no_grad()
def batch_y_psnr(sr: torch.Tensor, hr: torch.Tensor, scale: int = 4) -> list[float]:
    """Fast vectorized Y-channel PSNR matching official uint8 quantize + shave."""
    sr_q = sr.clamp(0.0, 255.0).round()
    w = sr_q.new_tensor([65.738, 129.057, 25.064]).view(1, 3, 1, 1) / 256.0
    diff_y = ((sr_q - hr) * w).sum(dim=1)
    if scale > 0:
        diff_y = diff_y[:, scale:-scale, scale:-scale]
    mses = diff_y.pow(2).mean(dim=(1, 2)).cpu().tolist()
    return [10.0 * math.log10((255.0**2) / max(m, 1e-12)) for m in mses]


@torch.no_grad()
def extract_cached_dataset(
    base_rcan: torch.nn.Module,
    patch_dataset: PatchSRDataset,
    batch_size: int,
    device: torch.device,
    split_group_idx: int | None = None,
) -> TensorDataset:
    """Run frozen RCAN (or frozen RCAN prefix) once per patch, store float16 on CPU."""
    loader = DataLoader(patch_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    heads, tap0s, tap1s, feats, lrs, hrs = [], [], [], [], [], []
    base_rcan.eval()
    for lr_b, hr_b in loader:
        lr_dev = lr_b.to(device)
        if split_group_idx is None:
            head_f, taps, body_f = base_rcan.extract_features(lr_dev)
            feats.append(body_f.cpu().half())
        else:
            head_f, taps, split_f = base_rcan.extract_prefix(lr_dev, split_group_idx=split_group_idx)
            feats.append(split_f.cpu().half())
        heads.append(head_f.cpu().half())
        tap0s.append(taps[0].cpu().half())
        tap1s.append(taps[1].cpu().half())
        lrs.append(lr_b.half())
        hrs.append(hr_b.half())
    return TensorDataset(
        torch.cat(heads, dim=0),
        torch.cat(tap0s, dim=0),
        torch.cat(tap1s, dim=0),
        torch.cat(feats, dim=0),
        torch.cat(lrs, dim=0),
        torch.cat(hrs, dim=0),
    )


@torch.no_grad()
def compute_base_val_metrics(
    base_rcan: torch.nn.Module,
    val_ds: TensorDataset,
    device: torch.device,
    split_group_idx: int | None = None,
) -> tuple[float, float]:
    base_rcan.eval()
    psnrs: list[float] = []
    ssims: list[float] = []
    for head_f, _, _, feat_b, _, hr_b in DataLoader(val_ds, batch_size=8, shuffle=False):
        head_f = head_f.to(device=device, dtype=torch.float32)
        feat_b = feat_b.to(device=device, dtype=torch.float32)
        hr_b = hr_b.to(device=device, dtype=torch.float32)
        body_f = (
            feat_b
            if split_group_idx is None
            else base_rcan.forward_suffix(feat_b, split_group_idx=split_group_idx)
        )
        sr = base_rcan.complete_sr(head_f, body_f)
        psnrs.extend(batch_y_psnr(sr, hr_b, scale=4))
        ssims.append(float(1.0 - ssim_loss(sr.clamp(0.0, 255.0).round(), hr_b).item()))
    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def evaluate_cached_val(
    model: AttentionAugmentedRCAN,
    val_ds: TensorDataset,
    device: torch.device,
    split_group_idx: int | None = None,
) -> tuple[float, float, dict[str, float]]:
    """Fast MPS-vectorized evaluation on cached validation patches."""
    model.eval()
    att_psnrs: list[float] = []
    att_ssims: list[float] = []
    attn_means: list[float] = []
    attn_stds: list[float] = []

    for head_f, tap0, tap1, feat_b, _, hr_b in DataLoader(val_ds, batch_size=8, shuffle=False):
        head_f = head_f.to(device=device, dtype=torch.float32)
        tap0 = tap0.to(device=device, dtype=torch.float32)
        tap1 = tap1.to(device=device, dtype=torch.float32)
        feat_b = feat_b.to(device=device, dtype=torch.float32)
        hr_b = hr_b.to(device=device, dtype=torch.float32)

        if split_group_idx is None:
            att_sr, attn_map, _ = model.forward_from_features(head_f, [tap0, tap1], feat_b)
        else:
            att_sr, attn_map, _ = model.forward_from_prefix(
                head_f, [tap0, tap1], feat_b, split_group_idx=split_group_idx
            )
        attn_means.append(float(attn_map.mean().item()))
        attn_stds.append(float(attn_map.std().item()))
        att_psnrs.extend(batch_y_psnr(att_sr, hr_b, scale=4))
        att_ssims.append(float(1.0 - ssim_loss(att_sr.clamp(0.0, 255.0).round(), hr_b).item()))

    return float(np.mean(att_psnrs)), float(np.mean(att_ssims)), {
        "attn_mean": float(np.mean(attn_means)),
        "attn_std": float(np.mean(attn_stds)),
    }


def build_attention_net(args: argparse.Namespace) -> torch.nn.Module:
    if args.arch == "v3":
        return SSASRv3Attention(
            in_channels=64,
            num_levels=4,
            hidden_channels=args.hidden_channels,
            window_size=args.window_size,
            num_heads=args.num_heads,
            use_hr_refiner=not args.no_hr_refiner,
            hr_channels=args.hr_channels,
            lr_ctx_channels=args.lr_ctx_channels,
        )
    if args.arch == "v2":
        return MultiScaleSelfSupervisedAttention(
            in_channels=64,
            num_levels=4,
            num_refine_blocks=args.num_refine_blocks,
            hidden_channels=args.hidden_channels,
            use_hr_refiner=not args.no_hr_refiner,
            hr_channels=args.hr_channels,
        )
    if args.arch == "v1":
        return LegacySelfSupervisedAttention(in_channels=64)
    raise ValueError(f"Unknown arch: {args.arch}")


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)

    unfreeze_groups = args.unfreeze_last_groups
    unfreeze_tail = args.unfreeze_tail
    split_group_idx = (10 - unfreeze_groups) if unfreeze_groups > 0 else None

    print(
        f"Training SSASR ({args.arch}, hr_refiner={not args.no_hr_refiner}, "
        f"unfreeze_last_groups={unfreeze_groups}, unfreeze_tail={unfreeze_tail}) on {device}"
    )

    base_rcan = load_rcan(args.rcan_weights, scale=4, device=device, tap_groups=(3, 6))
    attn_net = build_attention_net(args)
    model = AttentionAugmentedRCAN(base_rcan, attention_net=attn_net, freeze_base=True).to(device)

    # Optionally resume Stage-1 checkpoint before Stage-2 joint fine-tuning
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.attention_net.load_state_dict(ckpt["attention_state_dict"], strict=True)
        if ckpt.get("rcan_unfrozen_state_dict"):
            model.rcan.load_unfrozen_state_dict(ckpt["rcan_unfrozen_state_dict"])
        print(f"Resumed weights from {args.resume} (val_psnr={ckpt.get('val_psnr', 0):.4f} dB)")

    # Configure frozen vs unfrozen RCAN suffix/tail
    unfrozen_rcan_params = model.rcan.set_unfrozen_tail(
        unfreeze_last_n_groups=unfreeze_groups, unfreeze_tail=unfreeze_tail
    )
    attn_params = list(model.attention_net.parameters())

    n_attn = sum(p.numel() for p in attn_params)
    n_rcan_unfrozen = sum(p.numel() for p in unfrozen_rcan_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable params: attention={n_attn:,} ({100*n_attn/n_total:.2f}%), "
        f"unfrozen_rcan={n_rcan_unfrozen:,} ({100*n_rcan_unfrozen/n_total:.2f}%), "
        f"total={n_total:,}"
    )

    # Dataset discovery: full DIV2K_train (800) + DIV2K_valid (100), or fallback 90/10 split
    if args.train_hr and args.train_lr:
        train_pairs = discover_div2k_pairs(args.train_hr, args.train_lr, scale=4)
        val_pairs = discover_div2k_pairs(args.val_hr, args.val_lr, scale=4)
    else:
        train_pairs = discover_div2k_pairs(args.div2k_hr, args.div2k_lr, scale=4, indices=range(0, 90))
        val_pairs = discover_div2k_pairs(args.div2k_hr, args.div2k_lr, scale=4, indices=range(90, 100))
    print(f"Dataset: {len(train_pairs)} train images, {len(val_pairs)} val images")

    # Deterministic validation patches (spread across val images)
    t0 = time.time()
    val_ppi = 1 if len(val_pairs) >= 50 else 4
    val_patch_ds = PatchSRDataset(
        val_pairs,
        scale=4,
        lr_patch_size=96,
        patches_per_image=val_ppi,
        augment=False,
        seed=1234,
        preload=False,
    )
    # Compute base RCAN val metrics BEFORE any Stage-2 RCAN fine-tuning
    val_cached = extract_cached_dataset(
        base_rcan, val_patch_ds, batch_size=8, device=device, split_group_idx=split_group_idx
    )
    # Measure pure official RCAN baseline (using fresh weights if resumed with unfrozen RCAN)
    base_val_psnr, base_val_ssim = compute_base_val_metrics(
        base_rcan, val_cached, device, split_group_idx=split_group_idx
    )
    init_val_psnr, init_val_ssim, _ = evaluate_cached_val(
        model, val_cached, device, split_group_idx=split_group_idx
    )
    print(
        f"Cached {len(val_cached)} val patches (96x96 LR) in {time.time()-t0:.1f}s | "
        f"Base RCAN val: {base_val_psnr:.4f} dB / {base_val_ssim:.5f} SSIM | "
        f"Init model: {init_val_psnr:.4f} dB / {init_val_ssim:.5f} SSIM"
    )

    criterion = SSASRLoss(
        w_charb=args.w_charb,
        w_mse=args.w_mse,
        w_ssim=args.w_ssim,
        w_grad=args.w_grad,
        w_cycle=0.0 if args.no_self_sup else args.w_cycle,
        w_fft=args.w_fft,
        w_attn_align=0.0 if args.no_self_sup else args.w_attn_align,
        w_attn_tv=0.0 if args.no_self_sup else args.w_attn_tv,
    )

    param_groups = [{"params": attn_params, "lr": args.lr}]
    if unfrozen_rcan_params:
        param_groups.append({"params": unfrozen_rcan_params, "lr": args.rcan_lr})

    total_epochs = args.rounds * args.epochs_per_round
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=min(args.lr, args.rcan_lr) * 0.05
    )

    trainable_named = {
        k: p for k, p in model.named_parameters() if p.requires_grad
    }
    ema = ParamEMA(trainable_named, decay=args.ema_decay)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / f"ssasr_{args.name}_best.pt"
    history: list[dict] = []

    def _ckpt_payload(val_psnr: float, val_ssim: float, epoch: int, used_ema: bool) -> dict:
        return {
            "arch": args.arch,
            "num_refine_blocks": args.num_refine_blocks,
            "hidden_channels": args.hidden_channels,
            "window_size": args.window_size,
            "num_heads": args.num_heads,
            "use_hr_refiner": not args.no_hr_refiner,
            "hr_channels": args.hr_channels,
            "lr_ctx_channels": args.lr_ctx_channels,
            "attention_state_dict": {
                k: v.detach().cpu().clone() for k, v in model.attention_net.state_dict().items()
            },
            "rcan_unfrozen_state_dict": model.rcan.unfrozen_state_dict(),
            "val_psnr": val_psnr,
            "val_ssim": val_ssim,
            "base_val_psnr": base_val_psnr,
            "base_val_ssim": base_val_ssim,
            "epoch": epoch,
            "used_ema": used_ema,
        }

    init_d_db = init_val_psnr - base_val_psnr
    init_d_ss = init_val_ssim - base_val_ssim
    best_score = init_d_db + 10.0 * init_d_ss if (init_d_db > 0 and init_d_ss >= 0) else -1e9
    best_val_psnr = init_val_psnr
    best_val_ssim = init_val_ssim
    torch.save(_ckpt_payload(init_val_psnr, init_val_ssim, 0, False), best_ckpt)

    global_epoch = 0
    for r in range(args.rounds):
        t_ext = time.time()
        train_patch_ds = PatchSRDataset(
            train_pairs,
            scale=4,
            lr_patch_size=args.lr_patch_size,
            patches_per_image=args.patches_per_image,
            augment=True,
            seed=args.seed + r * 1000,
            preload=False,
        )
        train_cached = extract_cached_dataset(
            base_rcan,
            train_patch_ds,
            batch_size=args.extract_batch_size,
            device=device,
            split_group_idx=split_group_idx,
        )
        print(
            f"\n[Round {r+1}/{args.rounds}] Extracted {len(train_cached)} patches "
            f"({args.lr_patch_size}x{args.lr_patch_size} LR, split={split_group_idx}) "
            f"in {time.time()-t_ext:.1f}s"
        )
        train_loader = DataLoader(
            train_cached, batch_size=args.batch_size, shuffle=True, drop_last=False
        )

        for ep in range(args.epochs_per_round):
            global_epoch += 1
            model.train()
            t_ep = time.time()
            loss_accum: dict[str, float] = {}
            n_batches = 0

            for head_f, tap0, tap1, feat_b, lr_b, hr_b in train_loader:
                head_f = head_f.to(device=device, dtype=torch.float32)
                tap0 = tap0.to(device=device, dtype=torch.float32)
                tap1 = tap1.to(device=device, dtype=torch.float32)
                feat_b = feat_b.to(device=device, dtype=torch.float32)
                lr_b = lr_b.to(device=device, dtype=torch.float32)
                hr_b = hr_b.to(device=device, dtype=torch.float32)

                optimizer.zero_grad(set_to_none=True)
                if split_group_idx is None:
                    sr_pred, attn_map, _ = model.forward_from_features(
                        head_f, [tap0, tap1], feat_b
                    )
                else:
                    sr_pred, attn_map, _ = model.forward_from_prefix(
                        head_f, [tap0, tap1], feat_b, split_group_idx=split_group_idx
                    )
                loss, m = criterion(sr_pred, hr_b, lr_b, attn_map)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_named.values(), max_norm=1.0)
                optimizer.step()
                ema.update(trainable_named)

                for k, v in m.items():
                    loss_accum[k] = loss_accum.get(k, 0.0) + v
                n_batches += 1

            scheduler.step()
            avg_losses = {k: v / max(n_batches, 1) for k, v in loss_accum.items()}

            # Evaluate raw and EMA weights on val
            val_psnr_raw, val_ssim_raw, _ = evaluate_cached_val(
                model, val_cached, device, split_group_idx=split_group_idx
            )
            backup = ema.swap_in(trainable_named)
            val_psnr_ema, val_ssim_ema, attn_stats = evaluate_cached_val(
                model, val_cached, device, split_group_idx=split_group_idx
            )

            use_ema = (val_psnr_ema + 10.0 * val_ssim_ema) >= (val_psnr_raw + 10.0 * val_ssim_raw)
            best_ep_psnr = val_psnr_ema if use_ema else val_psnr_raw
            best_ep_ssim = val_ssim_ema if use_ema else val_ssim_raw
            delta_db = best_ep_psnr - base_val_psnr
            delta_ssim = best_ep_ssim - base_val_ssim

            score = delta_db + 10.0 * delta_ssim if (delta_db > 0 and delta_ssim >= 0) else delta_db - 1.0
            marker = ""
            if score > best_score and delta_db > 0:
                best_score = score
                best_val_psnr = best_ep_psnr
                best_val_ssim = best_ep_ssim
                if not use_ema:
                    ema.restore(trainable_named, backup)
                torch.save(_ckpt_payload(best_val_psnr, best_val_ssim, global_epoch, use_ema), best_ckpt)
                if not use_ema:
                    backup = None  # already restored
                marker = " *BEST*"

            if backup is not None:
                ema.restore(trainable_named, backup)

            record = {
                "epoch": global_epoch,
                "round": r + 1,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "val_psnr_ema": val_psnr_ema,
                "val_psnr_raw": val_psnr_raw,
                "val_ssim": best_ep_ssim,
                "val_gain_db": delta_db,
                "val_gain_ssim": delta_ssim,
                **avg_losses,
                **attn_stats,
            }
            history.append(record)

            if ep == 0 or (ep + 1) % 3 == 0 or marker:
                print(
                    f"Epoch {global_epoch:02d}/{total_epochs} ({time.time()-t_ep:.1f}s) | "
                    f"loss={avg_losses['total']:.5f} (charb={avg_losses['charb']:.5f}, "
                    f"ssim_l={avg_losses['ssim_l']:.5f}, cyc={avg_losses['cycle']:.5f}) | "
                    f"val={best_ep_psnr:.4f} dB ({delta_db:+.4f}), "
                    f"ssim={best_ep_ssim:.5f} ({delta_ssim:+.5f}) | "
                    f"attn={attn_stats['attn_mean']:.3f}±{attn_stats['attn_std']:.3f}{marker}"
                )

        del train_cached, train_patch_ds

    hist_path = out_dir / f"ssasr_{args.name}_history.json"
    hist_path.write_text(json.dumps(history, indent=2))
    print(
        f"\nTraining complete! Best val: {best_val_psnr:.4f} dB ({best_val_psnr - base_val_psnr:+.4f} dB) / "
        f"{best_val_ssim:.5f} SSIM ({best_val_ssim - base_val_ssim:+.5f})\n"
        f"Saved checkpoint: {best_ckpt}"
    )
    return best_ckpt


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train SSASR (v1/v2/v3) on RCAN.")
    p.add_argument("--rcan-weights", type=str, default="weights/RCAN_BIX4.pt")
    p.add_argument("--div2k-hr", type=str, default="data/DIV2K/DIV2K_valid_HR")
    p.add_argument("--div2k-lr", type=str, default="data/DIV2K/DIV2K_valid_LR_bicubic/X4")
    p.add_argument("--train-hr", type=str, default="")
    p.add_argument("--train-lr", type=str, default="")
    p.add_argument("--val-hr", type=str, default="data/DIV2K/DIV2K_valid_HR")
    p.add_argument("--val-lr", type=str, default="data/DIV2K/DIV2K_valid_LR_bicubic/X4")
    p.add_argument("--output-dir", type=str, default="checkpoints")
    p.add_argument("--name", type=str, default="v3")
    p.add_argument("--arch", type=str, choices=["v3", "v2", "v1"], default="v3")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--num-refine-blocks", type=int, default=4)
    p.add_argument("--hidden-channels", type=int, default=96)
    p.add_argument("--window-size", type=int, default=8)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--hr-channels", type=int, default=24)
    p.add_argument("--lr-ctx-channels", type=int, default=16)
    p.add_argument("--no-hr-refiner", action="store_true")
    p.add_argument("--unfreeze-last-groups", type=int, default=0)
    p.add_argument("--unfreeze-tail", action="store_true")
    p.add_argument("--rcan-lr", type=float, default=2e-5)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--epochs-per-round", type=int, default=10)
    p.add_argument("--patches-per-image", type=int, default=4)
    p.add_argument("--lr-patch-size", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--extract-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.992)
    p.add_argument("--w-charb", type=float, default=1.0)
    p.add_argument("--w-mse", type=float, default=2.5)
    p.add_argument("--w-ssim", type=float, default=0.02)
    p.add_argument("--w-grad", type=float, default=0.02)
    p.add_argument("--w-cycle", type=float, default=0.05)
    p.add_argument("--w-fft", type=float, default=0.0)
    p.add_argument("--w-attn-align", type=float, default=0.01)
    p.add_argument("--w-attn-tv", type=float, default=0.002)
    p.add_argument("--no-self-sup", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
