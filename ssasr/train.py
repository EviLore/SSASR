"""Training script for SSASR on frozen official RCAN.

Uses multi-round cached frozen-RCAN feature extraction for fast MPS/CUDA
training, AdamW + CosineAnnealingLR + EMA, and strict train/val split on
DIV2K_valid (images 0..89 train, 90..99 val) while keeping Set5, Set14, and
BSD100 100% held out for final evaluation.
"""

from __future__ import annotations

import argparse
import copy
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


class ModelEMA:
    """Exponential Moving Average for trainable attention weights."""

    def __init__(self, module: torch.nn.Module, decay: float = 0.992) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(module).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, module: torch.nn.Module) -> None:
        for s_p, m_p in zip(self.shadow.parameters(), module.parameters()):
            s_p.data.mul_(self.decay).add_(m_p.data, alpha=1.0 - self.decay)
        for s_b, m_b in zip(self.shadow.buffers(), module.buffers()):
            s_b.data.copy_(m_b.data)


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
) -> TensorDataset:
    """Run frozen RCAN once per patch and store float16 features in CPU RAM."""
    loader = DataLoader(patch_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    heads, tap0s, tap1s, bodies, lrs, hrs = [], [], [], [], [], []
    base_rcan.eval()
    for lr_b, hr_b in loader:
        lr_dev = lr_b.to(device)
        head_f, taps, body_f = base_rcan.extract_features(lr_dev)
        heads.append(head_f.cpu().half())
        tap0s.append(taps[0].cpu().half())
        tap1s.append(taps[1].cpu().half())
        bodies.append(body_f.cpu().half())
        lrs.append(lr_b.half())
        hrs.append(hr_b.half())
    return TensorDataset(
        torch.cat(heads, dim=0),
        torch.cat(tap0s, dim=0),
        torch.cat(tap1s, dim=0),
        torch.cat(bodies, dim=0),
        torch.cat(lrs, dim=0),
        torch.cat(hrs, dim=0),
    )


@torch.no_grad()
def compute_base_val_metrics(
    base_rcan: torch.nn.Module, val_ds: TensorDataset, device: torch.device
) -> tuple[float, float]:
    base_rcan.eval()
    psnrs: list[float] = []
    ssims: list[float] = []
    for head_f, _, _, body_f, _, hr_b in DataLoader(val_ds, batch_size=8, shuffle=False):
        head_f = head_f.to(device=device, dtype=torch.float32)
        body_f = body_f.to(device=device, dtype=torch.float32)
        hr_b = hr_b.to(device=device, dtype=torch.float32)
        sr = base_rcan.complete_sr(head_f, body_f)
        psnrs.extend(batch_y_psnr(sr, hr_b, scale=4))
        ssims.append(float(1.0 - ssim_loss(sr.clamp(0.0, 255.0).round(), hr_b).item()))
    return float(np.mean(psnrs)), float(np.mean(ssims))


@torch.no_grad()
def evaluate_cached_val(
    model: AttentionAugmentedRCAN,
    val_ds: TensorDataset,
    device: torch.device,
    attn_override: torch.nn.Module | None = None,
) -> tuple[float, float, dict[str, float]]:
    """Fast MPS-vectorized evaluation on cached DIV2K validation patches."""
    orig_attn = model.attention_net
    if attn_override is not None:
        model.attention_net = attn_override
    model.eval()

    att_psnrs: list[float] = []
    att_ssims: list[float] = []
    attn_means: list[float] = []
    attn_stds: list[float] = []

    for head_f, tap0, tap1, body_f, _, hr_b in DataLoader(val_ds, batch_size=8, shuffle=False):
        head_f = head_f.to(device=device, dtype=torch.float32)
        tap0 = tap0.to(device=device, dtype=torch.float32)
        tap1 = tap1.to(device=device, dtype=torch.float32)
        body_f = body_f.to(device=device, dtype=torch.float32)
        hr_b = hr_b.to(device=device, dtype=torch.float32)

        att_sr, attn_map, _ = model.forward_from_features(head_f, [tap0, tap1], body_f)
        attn_means.append(float(attn_map.mean().item()))
        attn_stds.append(float(attn_map.std().item()))
        att_psnrs.extend(batch_y_psnr(att_sr, hr_b, scale=4))
        att_ssims.append(float(1.0 - ssim_loss(att_sr.clamp(0.0, 255.0).round(), hr_b).item()))

    model.attention_net = orig_attn
    return float(np.mean(att_psnrs)), float(np.mean(att_ssims)), {
        "attn_mean": float(np.mean(attn_means)),
        "attn_std": float(np.mean(attn_stds)),
    }


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device(args.device)
    print(f"Training SSASR ({args.arch}, hr_refiner={not args.no_hr_refiner}) on device: {device}")

    base_rcan = load_rcan(args.rcan_weights, scale=4, device=device, tap_groups=(3, 6))

    if args.arch == "v2":
        attn_net = MultiScaleSelfSupervisedAttention(
            in_channels=64,
            num_levels=4,
            num_refine_blocks=args.num_refine_blocks,
            hidden_channels=args.hidden_channels,
            use_hr_refiner=not args.no_hr_refiner,
            hr_channels=args.hr_channels,
        )
    elif args.arch == "v1":
        attn_net = LegacySelfSupervisedAttention(in_channels=64)
    else:
        raise ValueError(f"Unknown arch: {args.arch}")

    model = AttentionAugmentedRCAN(base_rcan, attention_net=attn_net, freeze_base=True).to(device)
    trainable_params = sum(p.numel() for p in model.attention_net.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable SSASR params: {trainable_params:,} / {total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)"
    )

    # Strict train/val split of DIV2K_valid (0..89 train, 90..99 val)
    train_pairs = discover_div2k_pairs(args.div2k_hr, args.div2k_lr, scale=4, indices=range(0, 90))
    val_pairs = discover_div2k_pairs(args.div2k_hr, args.div2k_lr, scale=4, indices=range(90, 100))
    print(f"DIV2K split: {len(train_pairs)} train images, {len(val_pairs)} val images")

    t0 = time.time()
    val_patch_ds = PatchSRDataset(
        val_pairs,
        scale=4,
        lr_patch_size=96,
        patches_per_image=4,
        augment=False,
        seed=1234,
    )
    val_cached = extract_cached_dataset(base_rcan, val_patch_ds, batch_size=8, device=device)
    base_val_psnr, base_val_ssim = compute_base_val_metrics(base_rcan, val_cached, device)
    init_val_psnr, init_val_ssim, _ = evaluate_cached_val(model, val_cached, device)
    print(
        f"Cached {len(val_cached)} val patches in {time.time()-t0:.1f}s | "
        f"Base RCAN val: {base_val_psnr:.4f} dB / {base_val_ssim:.5f} SSIM | "
        f"Init SSASR: {init_val_psnr:.4f} dB / {init_val_ssim:.5f} SSIM"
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

    total_epochs = args.rounds * args.epochs_per_round
    optimizer = torch.optim.AdamW(
        model.attention_net.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs, eta_min=args.lr * 0.01
    )
    ema = ModelEMA(model.attention_net, decay=args.ema_decay)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / f"ssasr_{args.name}_best.pt"
    history: list[dict] = []

    def _ckpt_payload(state_dict: dict, val_psnr: float, epoch: int, used_ema: bool) -> dict:
        return {
            "arch": args.arch,
            "num_refine_blocks": args.num_refine_blocks,
            "hidden_channels": args.hidden_channels,
            "use_hr_refiner": not args.no_hr_refiner,
            "hr_channels": args.hr_channels,
            "attention_state_dict": state_dict,
            "val_psnr": val_psnr,
            "base_val_psnr": base_val_psnr,
            "epoch": epoch,
            "used_ema": used_ema,
        }

    best_score = -1e9
    best_val_psnr = base_val_psnr
    best_val_ssim = base_val_ssim
    torch.save(_ckpt_payload(ema.shadow.state_dict(), init_val_psnr, 0, True), best_ckpt)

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
        )
        train_cached = extract_cached_dataset(
            base_rcan, train_patch_ds, batch_size=args.extract_batch_size, device=device
        )
        print(
            f"\n[Round {r+1}/{args.rounds}] Extracted {len(train_cached)} patches "
            f"({args.lr_patch_size}x{args.lr_patch_size} LR) in {time.time()-t_ext:.1f}s"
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

            for head_f, tap0, tap1, body_f, lr_b, hr_b in train_loader:
                head_f = head_f.to(device=device, dtype=torch.float32)
                tap0 = tap0.to(device=device, dtype=torch.float32)
                tap1 = tap1.to(device=device, dtype=torch.float32)
                body_f = body_f.to(device=device, dtype=torch.float32)
                lr_b = lr_b.to(device=device, dtype=torch.float32)
                hr_b = hr_b.to(device=device, dtype=torch.float32)

                optimizer.zero_grad(set_to_none=True)
                sr_pred, attn_map, _ = model.forward_from_features(
                    head_f, [tap0, tap1], body_f
                )
                loss, m = criterion(sr_pred, hr_b, lr_b, attn_map)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.attention_net.parameters(), max_norm=1.0)
                optimizer.step()
                ema.update(model.attention_net)

                for k, v in m.items():
                    loss_accum[k] = loss_accum.get(k, 0.0) + v
                n_batches += 1

            scheduler.step()
            avg_losses = {k: v / max(n_batches, 1) for k, v in loss_accum.items()}

            val_psnr_ema, val_ssim_ema, attn_stats = evaluate_cached_val(
                model, val_cached, device, attn_override=ema.shadow
            )
            val_psnr_raw, val_ssim_raw, _ = evaluate_cached_val(model, val_cached, device)
            best_ep_psnr = max(val_psnr_ema, val_psnr_raw)
            use_ema = val_psnr_ema >= val_psnr_raw
            best_ep_ssim = val_ssim_ema if use_ema else val_ssim_raw
            delta_db = best_ep_psnr - base_val_psnr
            delta_ssim = best_ep_ssim - base_val_ssim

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

            marker = ""
            # Prefer models that improve both PSNR and SSIM; fallback to PSNR gain
            score = delta_db + 10.0 * delta_ssim if (delta_db > 0 and delta_ssim >= 0) else delta_db - 1.0
            if score > best_score and delta_db > 0:
                best_score = score
                best_val_psnr = best_ep_psnr
                best_val_ssim = best_ep_ssim
                best_state = (
                    ema.shadow.state_dict() if use_ema else model.attention_net.state_dict()
                )
                torch.save(
                    _ckpt_payload(best_state, best_val_psnr, global_epoch, use_ema),
                    best_ckpt,
                )
                marker = " *BEST*"

            if ep == 0 or (ep + 1) % 5 == 0 or marker:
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
    p = argparse.ArgumentParser(description="Train SSASR on frozen official RCAN.")
    p.add_argument("--rcan-weights", type=str, default="weights/RCAN_BIX4.pt")
    p.add_argument("--div2k-hr", type=str, default="data/DIV2K/DIV2K_valid_HR")
    p.add_argument("--div2k-lr", type=str, default="data/DIV2K/DIV2K_valid_LR_bicubic/X4")
    p.add_argument("--output-dir", type=str, default="checkpoints")
    p.add_argument("--name", type=str, default="v2")
    p.add_argument("--arch", type=str, choices=["v2", "v1"], default="v2")
    p.add_argument("--num-refine-blocks", type=int, default=4)
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--hr-channels", type=int, default=16)
    p.add_argument("--no-hr-refiner", action="store_true")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--epochs-per-round", type=int, default=12)
    p.add_argument("--patches-per-image", type=int, default=20)
    p.add_argument("--lr-patch-size", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--extract-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.99)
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
