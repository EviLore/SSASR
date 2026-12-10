"""Export curated benchmark images, hero README figure, and client-side ONNX 4x SR model."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from ssasr.data import PairedSRDataset, discover_benchmark_pairs
from ssasr.evaluate import load_ssasr_checkpoint
from ssasr.metrics import calc_psnr, calc_ssim
from ssasr.models.attention import WindowAttentionBlock

CURATED_SCENES = [
    {"bench": "BSD100", "name": "img_085", "title": "Windsurfer", "tag": "BSD100 · Top PSNR (+0.093 dB)"},
    {"bench": "BSD100", "name": "img_100", "title": "Snowy Barn", "tag": "BSD100 · Sharp Edges (+0.089 dB)"},
    {"bench": "BSD100", "name": "img_029", "title": "Coyote on Ridge", "tag": "BSD100 · Silhouette (+0.086 dB)"},
    {"bench": "BSD100", "name": "img_016", "title": "Ocelot in Branches", "tag": "BSD100 · Fine Texture (+0.078 dB)"},
    {"bench": "BSD100", "name": "img_020", "title": "Canopy Tree", "tag": "BSD100 · Backlit Foliage (+0.070 dB)"},
    {"bench": "Set14", "name": "img_003", "title": "Bridge", "tag": "Set14 · Top Gain (+0.060 dB)"},
    {"bench": "Set14", "name": "img_004", "title": "Coastguard", "tag": "Set14 · Ripples (+0.040 dB)"},
    {"bench": "Set14", "name": "img_014", "title": "Zebra", "tag": "Set14 · Self-Similarity (+0.037 dB)"},
    {"bench": "Set14", "name": "img_001", "title": "Baboon", "tag": "Set14 · Whiskers & Fur"},
    {"bench": "Set5", "name": "img_003", "title": "Butterfly", "tag": "Set5 · Wing Veins"},
]


def _to_uint8_hwc(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().float()
    if arr.ndim == 4:
        arr = arr[0]
    arr = arr.permute(1, 2, 0).numpy()
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def _save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, format="PNG", optimize=True)


def _export_curated_scenes(
    base_rcan: nn.Module,
    model: nn.Module,
    benchmarks_root: Path,
    docs_dir: Path,
    results_dir: Path,
    device: torch.device,
) -> list[dict]:
    """Run Official RCAN & SSASR on curated scenes, export lossless PNGs + overview figure."""
    datasets: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for bench in ("Set5", "Set14", "BSD100"):
        ds = PairedSRDataset(discover_benchmark_pairs(benchmarks_root / bench, scale=4), scale=4)
        datasets[bench] = {}
        for i in range(len(ds)):
            lr, hr, name = ds[i]
            datasets[bench][name] = (lr, hr)

    scenes_meta = []
    hero_cache = {}

    with torch.no_grad():
        for spec in CURATED_SCENES:
            bench = spec["bench"]
            img_name = spec["name"]
            scene_id = f"{bench}_{img_name}"
            lr, hr = datasets[bench][img_name]
            lr_b = lr.unsqueeze(0).to(device)

            base_sr = base_rcan(lr_b)
            att_sr, attn_map, _ = model(lr_b)

            # Standard 4x Bicubic baseline for visual comparison
            bicubic_sr = F.interpolate(
                lr_b, size=hr.shape[-2:], mode="bicubic", align_corners=False
            ).clamp(0.0, 255.0)

            bic_psnr = calc_psnr(bicubic_sr, hr, scale=4)
            bic_ssim = calc_ssim(bicubic_sr, hr, scale=4)
            b_psnr = calc_psnr(base_sr, hr, scale=4)
            a_psnr = calc_psnr(att_sr, hr, scale=4)
            b_ssim = calc_ssim(base_sr, hr, scale=4)
            a_ssim = calc_ssim(att_sr, hr, scale=4)

            lr_u8 = _to_uint8_hwc(lr)
            bic_u8 = _to_uint8_hwc(bicubic_sr)
            rcan_u8 = _to_uint8_hwc(base_sr)
            ssasr_u8 = _to_uint8_hwc(att_sr)
            hr_u8 = _to_uint8_hwc(hr)

            # Smoothly upsample learned [0,1] spatial attention map to HR resolution for WebGL shader & 3D terrain
            attn_hr = (
                F.interpolate(attn_map, size=hr.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                .detach()
                .cpu()
                .numpy()
            )
            attn_u8 = np.clip(np.round(attn_hr * 255.0), 0, 255).astype(np.uint8)

            sdir = docs_dir / "assets" / "scenes" / scene_id
            _save_png(lr_u8, sdir / "lr.png")
            _save_png(bic_u8, sdir / "bicubic.png")
            _save_png(rcan_u8, sdir / "rcan.png")
            _save_png(ssasr_u8, sdir / "ssasr.png")
            _save_png(hr_u8, sdir / "hr.png")
            _save_png(attn_u8, sdir / "attn.png")

            entry = {
                "id": scene_id,
                "bench": bench,
                "name": img_name,
                "title": spec["title"],
                "tag": spec["tag"],
                "lr_w": int(lr_u8.shape[1]),
                "lr_h": int(lr_u8.shape[0]),
                "hr_w": int(hr_u8.shape[1]),
                "hr_h": int(hr_u8.shape[0]),
                "bicubic_psnr": round(bic_psnr, 4),
                "bicubic_ssim": round(bic_ssim, 5),
                "rcan_psnr": round(b_psnr, 4),
                "rcan_ssim": round(b_ssim, 5),
                "ssasr_psnr": round(a_psnr, 4),
                "ssasr_ssim": round(a_ssim, 5),
                "psnr_gain": round(a_psnr - b_psnr, 4),
                "ssim_gain": round(a_ssim - b_ssim, 5),
                "attn_mean": round(float(attn_map.mean().item()), 4),
                "attn_std": round(float(attn_map.std().item()), 4),
            }
            scenes_meta.append(entry)
            print(
                f"  Exported {scene_id:<16} ({hr_u8.shape[1]}x{hr_u8.shape[0]}): "
                f"Bicubic={bic_psnr:.2f} | RCAN={b_psnr:.2f} -> SSASR={a_psnr:.2f} dB ({a_psnr-b_psnr:+.4f})"
            )

            if scene_id in ("BSD100_img_085", "BSD100_img_016", "Set14_img_014"):
                hero_cache[scene_id] = {
                    "meta": entry,
                    "bic": bic_u8,
                    "rcan": rcan_u8,
                    "ssasr": ssasr_u8,
                    "hr": hr_u8,
                    "attn": attn_hr,
                }

    # Generate crisp README overview visual featuring 3 high-gain benchmark scenes
    _save_readme_overview(hero_cache, results_dir / "overview_visual.png")

    # Load full pooled summary from existing benchmark reports
    eval_fin = json.loads((results_dir / "eval_ssasr_v3_final.json").read_text())
    eval_s1 = json.loads((results_dir / "eval_ssasr_v3_stage1.json").read_text())

    payload = {
        "summary": {
            "pooled_n": eval_fin["ALL_POOLED"]["psnr"]["n"],
            "rcan_psnr": round(eval_fin["ALL_POOLED"]["psnr"]["mean_base"], 4),
            "ssasr_psnr": round(eval_fin["ALL_POOLED"]["psnr"]["mean_method"], 4),
            "psnr_gain": round(eval_fin["ALL_POOLED"]["psnr"]["mean_diff"], 4),
            "psnr_wins": eval_fin["ALL_POOLED"]["psnr"]["wins"],
            "psnr_p": eval_fin["ALL_POOLED"]["psnr"]["p_value_ttest"],
            "rcan_ssim": round(eval_fin["ALL_POOLED"]["ssim"]["mean_base"], 4),
            "ssasr_ssim": round(eval_fin["ALL_POOLED"]["ssim"]["mean_method"], 4),
            "ssim_gain": round(eval_fin["ALL_POOLED"]["ssim"]["mean_diff"], 5),
            "ssim_wins": eval_fin["ALL_POOLED"]["ssim"]["wins"],
            "ssim_p": eval_fin["ALL_POOLED"]["ssim"]["p_value_ttest"],
            "frozen_ssim_wins": eval_s1["ALL_POOLED"]["ssim"]["wins"],
        },
        "scenes": scenes_meta,
    }
    data_out = docs_dir / "data" / "scenes.json"
    data_out.parent.mkdir(parents=True, exist_ok=True)
    data_out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {data_out}")
    return scenes_meta


def _save_readme_overview(hero_cache: dict, out_path: Path) -> None:
    """Create a 3-row high-impact README visual with zoomed crops, attention, and error reduction."""
    order = ["BSD100_img_085", "BSD100_img_016", "Set14_img_014"]
    rows = [hero_cache[k] for k in order if k in hero_cache]
    if not rows:
        return

    fig, axes = plt.subplots(len(rows), 5, figsize=(19.0, 3.65 * len(rows)), facecolor="white")
    if len(rows) == 1:
        axes = axes[None, :]

    col_titles = [
        "Bicubic (4×)",
        "Official RCAN (4×)",
        "SSASR (4×)",
        "Learned Self-Supervised Attention",
        "Error Reduction (Green = SSASR Wins)",
    ]

    for r_i, item in enumerate(rows):
        m = item["meta"]
        bic, rcan, ssasr, hr, attn = item["bic"], item["rcan"], item["ssasr"], item["hr"], item["attn"]
        err_base = np.abs(rcan.astype(np.float32) - hr.astype(np.float32)).mean(axis=2)
        err_att = np.abs(ssasr.astype(np.float32) - hr.astype(np.float32)).mean(axis=2)
        err_gain = err_base - err_att
        vmax = max(float(np.percentile(np.abs(err_gain), 99)), 1.0)

        imgs = [bic, rcan, ssasr]
        sub_labels = [
            f"{m['bench']} · {m['title']}\nBicubic: {m['bicubic_psnr']:.2f} dB",
            f"RCAN: {m['rcan_psnr']:.2f} dB | {m['rcan_ssim']:.4f}",
            f"SSASR: {m['ssasr_psnr']:.2f} dB ({m['psnr_gain']:+.3f})\nSSIM: {m['ssasr_ssim']:.4f} ({m['ssim_gain']:+.4f})",
        ]

        for c_i in range(3):
            ax = axes[r_i, c_i]
            ax.imshow(imgs[c_i])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            ax.set_xlabel(sub_labels[c_i], fontsize=9.2, fontweight="semibold" if c_i == 2 else "normal",
                          color="#0f766e" if c_i == 2 else "#1e293b", labelpad=5)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10.5, fontweight="bold", pad=8)

        ax_a = axes[r_i, 3]
        ax_a.imshow(attn, cmap="inferno", vmin=0.0, vmax=1.0)
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        ax_a.set_xlabel(f"Attention mean={m['attn_mean']:.3f}, std={m['attn_std']:.3f}", fontsize=9.0, color="#334155", labelpad=5)
        if r_i == 0:
            ax_a.set_title(col_titles[3], fontsize=10.5, fontweight="bold", pad=8)

        ax_e = axes[r_i, 4]
        ax_e.imshow(err_gain, cmap="RdYlGn", vmin=-vmax, vmax=vmax)
        ax_e.set_xticks([])
        ax_e.set_yticks([])
        ax_e.set_xlabel("Green = lower pixel error than RCAN", fontsize=9.0, color="#334155", labelpad=5)
        if r_i == 0:
            ax_e.set_title(col_titles[4], fontsize=10.5, fontweight="bold", pad=8)

    plt.tight_layout(h_pad=1.6, w_pad=0.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


class _OnnxFriendlyWindowAttention(nn.Module):
    """Exact math equivalent of WindowAttentionBlock for fixed 64x64 ONNX opset-17 export.

    Replaces F.scaled_dot_product_attention with explicit matmul/softmax and avoids
    dynamic reflect-padding branches so onnxruntime-web WASM executes cleanly everywhere.
    """

    def __init__(self, orig: WindowAttentionBlock, fixed_hw: int = 64) -> None:
        super().__init__()
        self.dim = orig.dim
        self.num_heads = orig.num_heads
        self.head_dim = orig.head_dim
        self.window_size = orig.window_size
        self.shift_size = orig.shift_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = orig.norm1
        self.qkv = orig.qkv
        self.proj = orig.proj
        self.norm2 = orig.norm2
        self.ffn = orig.ffn

        # Precompute static relative position bias (+ shift mask if shifted) for fixed_hw x fixed_hw
        ws = self.window_size
        n = ws * ws
        nh = fixed_hw // ws
        nw = fixed_hw // ws
        rel_bias = (
            orig.relative_position_bias_table[orig.relative_position_index.view(-1)]
            .view(n, n, self.num_heads)
            .permute(2, 0, 1)
            .contiguous()
            .unsqueeze(0)
        )  # [1, num_heads, N, N]
        if self.shift_size > 0 and fixed_hw > ws:
            shift_mask = orig._compute_shift_mask(fixed_hw, fixed_hw, rel_bias.device, rel_bias.dtype)
            attn_bias = rel_bias.unsqueeze(0) + shift_mask.unsqueeze(0).unsqueeze(2)
            attn_bias = attn_bias.reshape(nh * nw, self.num_heads, n, n)
        else:
            attn_bias = rel_bias
        self.register_buffer("static_attn_bias", attn_bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ws = self.window_size
        nh, nw = h // ws, w // ws
        n = ws * ws

        shortcut = x
        t = x.permute(0, 2, 3, 1).contiguous()
        t = self.norm1(t)

        if self.shift_size > 0:
            ss = self.shift_size
            t = torch.cat([t[:, ss:, :, :], t[:, :ss, :, :]], dim=1)
            t = torch.cat([t[:, :, ss:, :], t[:, :, :ss, :]], dim=2)

        windows = (
            t.view(b, nh, ws, nw, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(b * nh * nw, n, c)
        )
        qkv = self.qkv(windows).reshape(b * nh * nw, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = torch.matmul(q * self.scale, k.transpose(-2, -1)) + self.static_attn_bias
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b * nh * nw, n, c)
        out = self.proj(out)

        out = (
            out.view(b, nh, nw, ws, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(b, h, w, c)
        )
        if self.shift_size > 0:
            ss = self.shift_size
            out = torch.cat([out[:, -ss:, :, :], out[:, :-ss, :, :]], dim=1)
            out = torch.cat([out[:, :, -ss:, :], out[:, :, :-ss, :]], dim=2)

        out = shortcut + out.permute(0, 3, 1, 2).contiguous()
        out = out + self.ffn(self.norm2(out))
        return out


class _SSASROnnxExportWrapper(nn.Module):
    """Exports [1, 3, 64, 64] LR [0,255] -> (sr_rgb [1, 3, 256, 256], attn_map [1, 1, 64, 64])."""

    def __init__(self, model: nn.Module, fixed_hw: int = 64) -> None:
        super().__init__()
        self.model = model
        # Swap WindowAttentionBlocks with ONNX-opset-17-friendly exact equivalents
        new_blocks = []
        for blk in self.model.attention_net.refine_blocks:
            if isinstance(blk, WindowAttentionBlock):
                new_blocks.append(_OnnxFriendlyWindowAttention(blk, fixed_hw=fixed_hw))
            else:
                new_blocks.append(blk)
        self.model.attention_net.refine_blocks = nn.Sequential(*new_blocks)

    def forward(self, lr_255: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sr, attn, _ = self.model(lr_255)
        return torch.clamp(sr, 0.0, 255.0), attn


def _compress_onnx_weights_fp16(in_path: Path, out_path: Path, min_elements: int = 64) -> None:
    """Store large FP32 weight initializers as FLOAT16 + Cast(->FLOAT) so graph runs in FP32 WASM at half size."""
    model = onnx.load(str(in_path))
    graph = model.graph

    new_initializers = []
    cast_nodes = []
    casted_names: dict[str, str] = {}

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements:
                fp16_name = f"{init.name}__fp16"
                arr_f16 = arr.astype(np.float16)
                new_initializers.append(numpy_helper.from_array(arr_f16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node("Cast", inputs=[fp16_name], outputs=[init.name], to=TensorProto.FLOAT)
                )
                casted_names[init.name] = fp16_name
                continue
        new_initializers.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)
    # Prepend Cast nodes before all compute nodes
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)

    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))


def export_ssasr_onnx(
    rcan_weights: Path,
    ckpt_path: Path,
    out_path: Path,
    fixed_hw: int = 64,
) -> None:
    """Export SSASR v3 Final to FP16-compressed ONNX and verify PyTorch vs ORT parity."""
    _, model_pt, _ = load_ssasr_checkpoint(rcan_weights, ckpt_path, torch.device("cpu"))
    _, model_wrap_src, _ = load_ssasr_checkpoint(rcan_weights, ckpt_path, torch.device("cpu"))
    wrapper = _SSASROnnxExportWrapper(model_wrap_src, fixed_hw=fixed_hw).eval()

    # Use a real deterministic synthetic + structured 64x64 test patch
    rng = np.random.default_rng(42)
    test_np = (rng.uniform(0, 255, size=(1, 3, fixed_hw, fixed_hw))).astype(np.float32)
    test_t = torch.from_numpy(test_np)

    with torch.no_grad():
        pt_sr, pt_attn, _ = model_pt(test_t)
        pt_sr = pt_sr.clamp(0.0, 255.0).numpy()
        pt_attn = pt_attn.numpy()

        wrap_sr, wrap_attn = wrapper(test_t)
        wrap_diff = float(np.max(np.abs(pt_sr - wrap_sr.numpy())))
        assert wrap_diff < 1e-3, f"ONNX wrapper diverges from PyTorch: max_diff={wrap_diff}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = out_path.with_suffix(".fp32.tmp.onnx")
    print(f"Exporting SSASR 4x ({fixed_hw}x{fixed_hw} -> {fixed_hw*4}x{fixed_hw*4}) to ONNX opset 17...")
    torch.onnx.export(
        wrapper,
        (test_t,),
        str(tmp_fp32),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["lr_rgb"],
        output_names=["sr_rgb", "attn_map"],
        dynamo=False,
    )

    _compress_onnx_weights_fp16(tmp_fp32, out_path)
    tmp_fp32.unlink(missing_ok=True)

    # Verify ONNX Runtime parity and latency
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    ort_sr, ort_attn = sess.run(None, {"lr_rgb": test_np})
    dt_ms = (time.perf_counter() - t0) * 1000.0

    sr_mae = float(np.mean(np.abs(pt_sr - ort_sr)))
    sr_max = float(np.max(np.abs(pt_sr - ort_sr)))
    attn_max = float(np.max(np.abs(pt_attn - ort_attn)))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Verified {out_path.name}: {size_mb:.2f} MB | "
        f"SR MAE={sr_mae:.4f}/255 (max={sr_max:.3f}) | Attn max={attn_max:.5f} | CPU={dt_ms:.0f} ms"
    )
    assert sr_mae < 0.15, f"FP16 ONNX SR MAE too high: {sr_mae}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SSASR web showcase assets and ONNX 4x model.")
    parser.add_argument("--rcan-weights", type=Path, default=Path("weights/RCAN_BIX4.pt"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ssasr_v3_final_best.pt"))
    parser.add_argument("--benchmarks-root", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--only-onnx", action="store_true")
    args = parser.parse_args()

    if not args.only_onnx:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Loading SSASR checkpoint ({args.checkpoint}) on {device}...")
        base_rcan, model, _ = load_ssasr_checkpoint(args.rcan_weights, args.checkpoint, device)

        _export_curated_scenes(
            base_rcan=base_rcan,
            model=model,
            benchmarks_root=args.benchmarks_root,
            docs_dir=args.docs_dir,
            results_dir=args.results_dir,
            device=device,
        )

    if not args.skip_onnx:
        export_ssasr_onnx(
            rcan_weights=args.rcan_weights,
            ckpt_path=args.checkpoint,
            out_path=args.docs_dir / "models" / "ssasr_x4_fp16.onnx",
            fixed_hw=64,
        )


if __name__ == "__main__":
    main()
