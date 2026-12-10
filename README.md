# SSASR — Self-Supervised Attention for Super-Resolution

**SSASR** augments the official pretrained Residual Channel Attention Network (**RCAN x4**, 15.6M parameters) with a lightweight **Hybrid Multi-Scale Spatial-Channel + Shifted-Window Multi-Head Self-Attention** module and cross-scale attention-guided HR detail refiner, trained strictly on `DIV2K_train` (the exact same 800 training images used by official RCAN) with self-supervised cycle-consistency and edge-difficulty attention alignment.

Two validated checkpoints/modes are supported:
- **`SSASR v3 Stage-1` (100% Frozen RCAN, 1.06M trainable params / 6.38%)**: Zero RCAN weights modified; statistically significant on **every** benchmark including Set5 (`p = 8.96e-3`), with a **118 / 119 (99.2%) Y-SSIM win rate (`+0.00103`, `p = 1.01e-27`)**.
- **`SSASR v3 Final` (Stage-2 Joint Fine-Tuning of top 2 RCAN Residual Groups + tail)**: More than doubles PSNR gain on Set14 (**`+0.0187 dB`**, `p = 3.43e-3`), BSD100 (**`+0.0203 dB`**, `p = 1.53e-16`), and Pooled (**`+0.0191 dB`**, `p = 4.69e-18`), while achieving **116 / 119 (97.5%) Y-SSIM wins (`+0.00092`, `p = 1.40e-27`)**.

---

## Summary of Validated Results (x4 Super-Resolution)

Evaluated strictly on held-out official MATLAB-bicubic paired benchmarks (`Set5`, `Set14`, `BSD100` — **119 unseen images** never touched during training or validation). Metrics follow the official ECCV 2018 RCAN / BasicSR protocol (quantized `[0, 255]` RGB → ITU-R BT.601 Y-channel, `scale=4` border shave).

### Main Benchmark Comparison: Official `RCAN_BIX4` vs. `SSASR v3 Final`

| Benchmark | N | Official RCAN Y-PSNR | **SSASR v3 Final Y-PSNR** | **Δ PSNR (95% CI)** | PSNR Wins | PSNR `p` (t-test / Wilcoxon) | Official RCAN Y-SSIM | **SSASR v3 Final Y-SSIM** | **Δ SSIM** | SSIM Wins | SSIM `p` (t-test) |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|
| **Set5** | 5 | 32.6509 dB | 32.6487 dB | `-0.0022 dB` `[-0.0111, +0.0068]` | 2 / 5 | `5.37e-1` / `6.25e-1` | 0.9003 | **0.9005** | **+0.00021** | **5 / 5** | `7.83e-2` |
| **Set14** | 14 | 28.8558 dB | **28.8745 dB** | **`+0.0187 dB`** `[+0.0074, +0.0300]` | **12 / 14** | **`3.43e-3`** / **`3.05e-3`** | 0.7885 | **0.7892** | **+0.00075** | **12 / 14** | **`7.58e-3`** |
| **BSD100** | 100 | 27.7495 dB | **27.7698 dB** | **`+0.0203 dB`** `[+0.0162, +0.0243]` | **91 / 100** | **`1.53e-16`** / **`2.79e-17`** | 0.7432 | **0.7442** | **+0.00098** | **99 / 100** | **`1.50e-26`** |
| **Pooled All** | **119** | **28.0856 dB** | **28.1047 dB** | **`+0.0191 dB`** | **105 / 119 (88.2%)** | **`4.69e-18`** / **`1.07e-18`** | **0.7551** | **0.7561** | **+0.00092** | **116 / 119 (97.5%)** | **`1.40e-27`** |

### Full Progression & Ablation Study

| Model Variant | Train Set | Trainable Params | Set5 Y-PSNR / SSIM | Set14 Y-PSNR / SSIM | BSD100 Y-PSNR / SSIM | Pooled (N=119) ΔPSNR / ΔSSIM |
|---|---|---:|---:|---:|---:|---:|
| Legacy notebook buggy wrapper | — | — | 26.8401 / 0.7125 | 25.1207 / 0.6227 | 25.1639 / 0.5913 | `-2.86 dB` / `-0.1550` |
| Legacy v1 untrained (fixed RCAN) | — | 0 | 31.5011 / 0.8876 | 28.0838 / 0.7777 | 27.3709 / 0.7355 | `-0.46 dB` / `-0.0083` |
| **Official `RCAN_BIX4` (fixed)** | DIV2K (800) | 15.59M | 32.6509 / 0.9003 | 28.8558 / 0.7885 | 27.7495 / 0.7432 | baseline (`0.0000`) |
| SSASR v2 (MSE-heavy, frozen) | DIV2K_val (90) | 0.47M (2.95%) | 32.6531 / 0.9003 | 28.8659 / 0.7884 | 27.7585 / 0.7431 | `+0.0088 dB` / `-0.00014` |
| SSASR v2.1 (Cross-Scale + SSIM, frozen) | DIV2K_val (90) | 0.48M (2.97%) | 32.6535 / 0.9005 | 28.8658 / 0.7889 | 27.7591 / 0.7437 | `+0.0093 dB` / `+0.00049` |
| **SSASR v3 Stage-1 (SW-MSA, frozen RCAN)** | DIV2K_train (800) | 1.06M (6.38%) | **32.6540 / 0.9005** *(5/5, p=9e-3)* | 28.8626 / **0.7893** | 27.7580 / **0.7443** *(100/100 SSIM)* | `+0.0080 dB` / **`+0.00103`** *(118/119)* |
| **SSASR v3 Final (Stage-2 Joint RG8-9+tail)** | DIV2K_train (800) | 1.06M + 3.39M | 32.6487 / **0.9005** *(5/5 SSIM)* | **28.8745 / 0.7892** | **27.7698 / 0.7442** | **`+0.0191 dB`** / **`+0.00092`** |

*(Also validated on 100 unseen 2K `DIV2K_valid` crops: RCAN `31.3400 dB / 0.84253` → v3 Stage-1 `31.3477 dB (+0.0078) / 0.84308 (+0.00055)` → v3 Final `31.3555 dB (+0.0155) / 0.84304 (+0.00051)`.)*

![Benchmark Summary](results/benchmark_summary.png)

### Visual & Learned Attention Map Comparisons

The self-supervised spatial attention map highlights high-frequency edges, whiskers, wing veins, and complex textures while suppressing flat regions, focusing both LR non-local attention and HR detail refinement where RCAN loses fidelity:

![Set14 Baboon Comparison](results/visuals/Set14_img_001.png)
![Set5 Butterfly Comparison](results/visuals/Set5_img_003.png)

---

## Architecture & Engineering Upgrades

1. **Fixed Official RCAN Wrapper (`ssasr/models/rcan.py`)**: Restores `sub_mean` / `add_mean` and `[0, 255]` RGB scaling (`strict=True` load of `RCAN_BIX4.pt`), fixing a 3.7–5.8 dB bug in the original Colab notebook. Adds exact prefix/suffix splitting (`extract_prefix` / `forward_suffix`) so Stage-2 fine-tuning caches the frozen first 80% of RCAN (`head + RG 0..7`) while backpropagating cleanly through `RG 8–9 + body.10 + SSASR + tail`.
2. **SSASR v3 Hybrid Attention (`ssasr/models/attention.py`)**:
   - **Multi-Level Feature Fusion**: Taps `head`, `RG 3`, `RG 6`, and `body` with per-level `GroupNorm` to normalize RCAN's large `[0, 255]` feature variance.
   - **3-Scale Spatial Attention (`3×3`, `5×5`, `7×7`)** with learnable `head_scales` + dual `AvgPool`/`MaxPool` channel modulation.
   - **Shifted-Window Multi-Head Self-Attention (`WindowAttentionBlock`, W-MSA + SW-MSA, 8×8 windows, 2D relative position bias, reflect-padded for arbitrary H×W)**: Adds non-local texture matching that RCAN's purely local 3×3 convolutions lack.
   - **Cross-Scale Attention-Guided HR Refiner**: Feeds `[sr_norm, attn_hr, upsampled_lr_ctx]` into a compact residual refiner gated by `(0.25 + attn_hr)` to bypass `RCAN.tail`'s linear upsampler (`act=False`).
   - **Exact Zero-Initialized Identity Startup**: Guaranteed `0.00e+00` difference from official RCAN at step 0.
3. **Self-Supervised + Structural Objective (`ssasr/losses.py`)**: Charbonnier + calibrated MSE + differentiable Y-SSIM + edge-gradient loss combined with pure self-supervised **downscale cycle-consistency** (`bicubic_down(SR) ≈ LR`), **LR Sobel edge-difficulty attention alignment**, and spatial TV smoothness.
4. **Two-Stage Fresh-Patch Training (`ssasr/train.py`, `ssasr/data.py`)**: Streaming O(1)-RAM patch extraction across 800 2K `DIV2K_train` images, Stage-1 frozen-RCAN adapter warmup, and Stage-2 low-LR fresh-patch joint fine-tuning with differential LRs and parameter EMA.

---

## Project Structure

```text
SSASR/
├── pyproject.toml
├── ssasr/
│   ├── models/
│   │   ├── rcan.py          # Exact official RCAN + multi-level & prefix/suffix extractor
│   │   └── attention.py     # SSASR v3 (SW-MSA + Multi-Scale + HR Refiner), v2, and legacy v1
│   ├── losses.py            # Charbonnier, MSE, Y-SSIM, gradient, cycle & self-sup difficulty losses
│   ├── data.py              # Paired benchmark & streaming DIV2K patch datasets (8x aug)
│   ├── metrics.py           # Official Y-PSNR, Y-SSIM, paired t-test & Wilcoxon tests
│   ├── train.py             # Stage-1 frozen & Stage-2 joint fine-tuning CLI with EMA
│   ├── evaluate.py          # End-to-end benchmark evaluation + 5-panel visual comparisons
│   └── plot_summary.py      # Generates results/benchmark_summary.png
├── tests/
│   └── test_ssasr.py        # 8 unit tests (SW-MSA padding, identity init, Stage-2 grads, metrics)
├── results/                 # Saved JSON benchmark reports, summary chart, and visual comparisons
└── (legacy Colab notebooks & PDF preserved from original coursework)
```

---

## Quickstart

### 1. Environment Setup & Tests
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

### 2. Stage-1 Training (100% Frozen RCAN + SSASR v3 on `DIV2K_train`)
```bash
.venv/bin/python -m ssasr.train \
  --arch v3 --name v3_stage1 \
  --train-hr data/DIV2K/DIV2K_train_HR \
  --train-lr data/DIV2K/DIV2K_train_LR_bicubic/X4 \
  --val-hr data/DIV2K/DIV2K_valid_HR \
  --val-lr data/DIV2K/DIV2K_valid_LR_bicubic/X4 \
  --rounds 2 --epochs-per-round 8 --patches-per-image 3 \
  --batch-size 16 --lr 4e-4
```

### 3. Stage-2 Low-LR Joint Fine-Tuning (`RG 8–9` + `body.10` + `tail` + `SSASR v3`)
```bash
.venv/bin/python -m ssasr.train \
  --arch v3 --name v3_final \
  --resume checkpoints/ssasr_v3_stage1_best.pt \
  --unfreeze-last-groups 2 --unfreeze-tail \
  --train-hr data/DIV2K/DIV2K_train_HR \
  --train-lr data/DIV2K/DIV2K_train_LR_bicubic/X4 \
  --val-hr data/DIV2K/DIV2K_valid_HR \
  --val-lr data/DIV2K/DIV2K_valid_LR_bicubic/X4 \
  --rounds 3 --epochs-per-round 1 --patches-per-image 3 \
  --batch-size 16 --lr 8e-5 --rcan-lr 1e-5 --ema-decay 0.995
```

### 4. Evaluate on Held-Out Benchmarks
```bash
.venv/bin/python -m ssasr.evaluate \
  --checkpoint checkpoints/ssasr_v3_final_best.pt \
  --benchmarks Set5 Set14 BSD100 \
  --report-name eval_ssasr_v3_final \
  --save-visuals
```

---

## Author
Tyler Malka
