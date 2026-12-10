# SSASR — Self-Supervised Attention for Super-Resolution

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x%20(MPS%20%7C%20CUDA%20%7C%20CPU)-ee4c2c)
![Tests](https://img.shields.io/badge/tests-8%20passing-brightgreen)
![Scale](https://img.shields.io/badge/Super--Resolution-4x%20Bicubic-informational)

**SSASR** is a modular PyTorch implementation and research study augmenting the official pretrained **Residual Channel Attention Network (`RCAN_BIX4`, 15.6M params)** with a lightweight **Hybrid Multi-Scale Spatial-Channel + Shifted-Window Multi-Head Self-Attention** module and cross-scale attention-guided HR detail refiner.

Trained strictly on the same 800-image `DIV2K_train` dataset as official RCAN—with zero extra training data and zero benchmark leakage—SSASR delivers **statistically significant improvements in both Y-PSNR and Y-SSIM** across 119 strictly held-out standard benchmark images (`Set5`, `Set14`, `BSD100`) and 100 unseen 2K `DIV2K_valid` images.

---

## Highlights

- **Exact Official Baseline Reproduction**: Standalone PyTorch `RCAN` loads official `RCAN_BIX4.pt` weights (`strict=True`) and matches the ECCV 2018 paper (`32.65 dB` Set5, `28.86 dB` Set14, `27.75 dB` BSD100).
- **Zero-Regression Identity Startup**: Both multiplicative spatial-channel gating and residual refinement heads are zero-initialized, guaranteeing exact `0.00e+00` output equivalence to official RCAN at step 0.
- **Non-Local + Multi-Scale Architecture**: Pairs RCAN's local 3×3 channel-attention features (`head`, `RG 3`, `RG 6`, `body`) with parallel `3×3 / 5×5 / 7×7` spatial attention heads, **8×8 Shifted-Window Multi-Head Self-Attention (W-MSA / SW-MSA)**, and a nonlinear cross-scale HR detail refiner that bypasses `RCAN.tail`'s linear upsampler.
- **Self-Supervised + Structural Training**: Combines pure self-supervised **downscale cycle-consistency** (`bicubic_down(SR) ≈ LR`), **LR Sobel edge-difficulty attention alignment**, and TV smoothness with Pareto-calibrated Charbonnier, MSE, differentiable Y-SSIM, and edge-gradient losses.
- **Fast Apple Silicon / GPU Pipeline**: Streaming O(1)-RAM patch extraction for 800 2K images and frozen-prefix (`head + RG 0..7`) feature caching enable full two-stage training on a single Apple Silicon laptop (MPS).

---

## Validated Benchmark Results (4× Super-Resolution)

All numbers follow the official ECCV 2018 RCAN / BasicSR evaluation protocol: quantized `[0, 255]` RGB → ITU-R BT.601 Y-channel with `scale=4` border shave on paired MATLAB-bicubic test sets. None of the 119 test images were used during training or model selection.

### Main Results: Official `RCAN_BIX4` vs. `SSASR v3 Final`

| Benchmark | Images | Official RCAN Y-PSNR | **SSASR v3 Final Y-PSNR** | **Δ Y-PSNR (95% CI)** | PSNR Wins | PSNR *p*-value *(t / Wilcoxon)* | Official RCAN Y-SSIM | **SSASR v3 Final Y-SSIM** | **Δ Y-SSIM** | SSIM Wins | SSIM *p*-value *(t-test)* |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---|
| **Set5** | 5 | 32.6509 dB | 32.6487 dB | `-0.0022 dB` `[-0.0111, +0.0068]` | 2 / 5 | `5.37e-1` / `6.25e-1` | 0.9003 | **0.9005** | **+0.00021** | **5 / 5** | `7.83e-2` |
| **Set14** | 14 | 28.8558 dB | **28.8745 dB** | **`+0.0187 dB`** `[+0.0074, +0.0300]` | **12 / 14** | **`3.43e-3`** / **`3.05e-3`** | 0.7885 | **0.7892** | **+0.00075** | **12 / 14** | **`7.58e-3`** |
| **BSD100** | 100 | 27.7495 dB | **27.7698 dB** | **`+0.0203 dB`** `[+0.0162, +0.0243]` | **91 / 100** | **`1.53e-16`** / **`2.79e-17`** | 0.7432 | **0.7442** | **+0.00098** | **99 / 100** | **`1.50e-26`** |
| **Pooled All** | **119** | **28.0856 dB** | **28.1047 dB** | **`+0.0191 dB`** | **105 / 119 (88.2%)** | **`4.69e-18`** / **`1.07e-18`** | **0.7551** | **0.7561** | **+0.00092** | **116 / 119 (97.5%)** | **`1.40e-27`** |

> **100% Frozen Backbone Mode (`SSASR v3 Stage-1`)**: Without modifying a single pretrained RCAN parameter (`1.06M` adapter params = 6.38%), Stage 1 achieves statistically significant gains on **all three** benchmarks including Set5 (**5/5 wins**, `+0.0031 dB`, `p = 8.96e-3`), **114/119 (95.8%) PSNR wins** (`+0.0080 dB`, `p = 3.13e-19`), and **118/119 (99.2%) SSIM wins** (`+0.00103`, `p = 1.01e-27`, including **100/100** on BSD100).
>
> **Unseen 2K `DIV2K_valid` (100 images)**: Official RCAN `31.3400 dB / 0.84253` → `v3 Stage-1` `31.3477 dB (+0.0078) / 0.84308 (+0.00055)` → `v3 Final` **`31.3555 dB (+0.0155) / 0.84304 (+0.00051)`**.

![Benchmark Progression and Per-Image Gain Distributions](results/benchmark_summary.png)

### Visual & Learned Spatial Attention Comparisons

Without explicit pixel-level attention labels, the self-supervised multi-scale attention module learns to focus sharply on high-frequency edges, whiskers, wing veins, and complex textures while suppressing flat regions:

![Set14 Baboon Visual Comparison](results/visuals/Set14_img_001.png)
![Set5 Butterfly Visual Comparison](results/visuals/Set5_img_003.png)

---

## Architecture Overview

```mermaid
flowchart LR
    LR["LR Input [0, 255]"] --> Pre["Frozen RCAN Prefix\n(sub_mean → head → RG 0..7)"]
    Pre -->|"head, RG 3, RG 6"| Fuse["Per-Level GroupNorm\n+ Multi-Level Fusion (96 ch)"]
    Pre --> Suf["RCAN Suffix\n(RG 8–9 → body.10)"]
    Suf -->|"body_feat"| Fuse
    Fuse --> MSA["3-Scale Spatial Heads\n(3×3, 5×5, 7×7) + Channel Gate"]
    Fuse --> Trunk["Hybrid Trunk\n(Multi-Scale DWConv + 8×8 W-MSA / SW-MSA)"]
    MSA -->|"spatial attn map [0,1]"| Trunk
    MSA -->|"zero-init modulation"| Add["Modulated body_feat\n+ head skip"]
    Suf --> Add
    Trunk -->|"zero-init Δfeat"| Add
    Add --> Tail["RCAN Tail (4× PixelShuffle)\n+ add_mean"]
    Tail --> HR["Cross-Scale Attention-Guided\nHR Refiner (zero-init)"]
    MSA -->|"upsampled attn_hr"| HR
    Trunk -->|"upsampled lr_ctx"| HR
    HR --> SR["SR Output (4×)"]
```

### Ablation & Iteration Progression

| Model Variant | Training Data | Trainable Params | Set5 PSNR / SSIM | Set14 PSNR / SSIM | BSD100 PSNR / SSIM | Pooled (N=119) ΔPSNR / ΔSSIM | Key Takeaway |
|---|---|---:|---:|---:|---:|---:|---|
| Legacy notebook buggy wrapper | — | — | 26.84 / 0.7125 | 25.12 / 0.6227 | 25.16 / 0.5913 | `-2.86 dB` / `-0.1550` | Missing `sub_mean`/`add_mean` + `[0, 1]` input bug |
| Legacy v1 untrained (fixed RCAN) | — | 0 | 31.50 / 0.8876 | 28.08 / 0.7777 | 27.37 / 0.7355 | `-0.46 dB` / `-0.0083` | Untrained multiplicative scaling hurts real RCAN |
| **Official `RCAN_BIX4` (fixed)** | DIV2K (800) | 15.59M | 32.6509 / 0.9003 | 28.8558 / 0.7885 | 27.7495 / 0.7432 | baseline (`0.0000`) | Matches ECCV 2018 paper |
| `SSASR v2` (MSE-heavy, frozen) | DIV2K_val (90) | 0.47M (2.95%) | 32.6531 / 0.9003 | 28.8659 / 0.7884 | 27.7585 / 0.7431 | `+0.0088` / `-0.00014` | Heavy MSE lifts PSNR (`114/119`) but smooths SSIM |
| `SSASR v2.1` (+SSIM & HR bridge) | DIV2K_val (90) | 0.48M (2.97%) | 32.6535 / 0.9005 | 28.8658 / 0.7889 | 27.7591 / 0.7437 | `+0.0093` / `+0.00049` | Pareto-calibrated loss lifts both PSNR & SSIM |
| **`SSASR v3 Stage-1`** (SW-MSA, frozen) | DIV2K_train (800) | 1.06M (6.38%) | **32.6540 / 0.9005** | 28.8626 / **0.7893** | 27.7580 / **0.7443** | `+0.0080` / **`+0.00103`** | 100% frozen RCAN; **118/119 SSIM wins** |
| **`SSASR v3 Final`** (Stage-2 joint) | DIV2K_train (800) | 1.06M + 3.39M | 32.6487 / **0.9005** | **28.8745 / 0.7892** | **27.7698 / 0.7442** | **`+0.0191`** / **`+0.00092`** | Fresh-patch joint fine-tuning doubles PSNR gain |

---

## Engineering Notes: Auditing & Productionizing the Original Prototype

This repository originally started as a graduate coursework exploration (Harvard Extension School CSCI E-82) in Google Colab notebooks (preserved in the repo root for provenance). Refactoring it into a rigorous, reproducible codebase uncovered and resolved four subtle ML engineering pitfalls:

1. **Normalization & Scale Mismatch (`-3.7` to `-5.8 dB`)**: Official `RCAN_BIX4.pt` expects `[0, 255]` inputs shifted by `sub_mean` (`[-114.44, -111.46, -103.02]`), whereas the original wrapper omitted `MeanShift` and fed `[0, 1]` tensors.
2. **Untrained Evaluation Artifact**: The original notebook's final evaluation cell instantiated a fresh `AttentionAugmentedRCAN` without training; the apparent gain came from random scaling partially compensating for the `[0, 1]` bug.
3. **Feature Scale & Residual Overshoot**: RCAN's internal feature standard deviations vary sharply by depth (`head ≈ 18.9`, `body ≈ 7.7`). Adding per-level `GroupNorm`, calibrated residual scales, and zero-initialized output projections stabilized optimization from epoch 1.
4. **PSNR–SSIM Trade-off & Patch-Bank Overfitting**: Adding a calibrated differentiable Y-SSIM + edge-gradient term flipped SSIM from negative to a 97.5–99.2% win rate, and switching Stage-2 fine-tuning to single-pass fresh-patch rounds eliminated patch-bank overfitting while doubling held-out PSNR gains.

---

## Repository Structure

```text
SSASR/
├── pyproject.toml                 # Package metadata & dependencies
├── ssasr/
│   ├── models/
│   │   ├── rcan.py                # Exact ECCV 2018 RCAN + multi-level & prefix/suffix extractor
│   │   └── attention.py           # SSASR v3 (W-MSA/SW-MSA + Multi-Scale + HR Refiner), v2, legacy v1
│   ├── losses.py                  # Charbonnier, MSE, Y-SSIM, gradient, cycle-consistency & difficulty alignment
│   ├── data.py                    # Paired MATLAB-bicubic benchmarks & streaming O(1)-RAM DIV2K patch loader
│   ├── metrics.py                 # Official Y-PSNR, Y-SSIM, paired t-test, Wilcoxon & 95% CI
│   ├── train.py                   # Two-stage CLI trainer (frozen warmup + low-LR joint fine-tuning + EMA)
│   ├── evaluate.py                # End-to-end benchmark evaluation & 5-panel visual comparison generator
│   └── plot_summary.py            # Reproduces results/benchmark_summary.png
├── tests/
│   └── test_ssasr.py              # 8 unit tests (RCAN parity, identity init, SW-MSA padding, Stage-2 grads, metrics)
├── results/                       # JSON evaluation reports, summary plots, and visual comparisons
└── *.ipynb / *.pdf                # Original CSCI E-82 coursework notebooks preserved for reference
```

---

## Quickstart

### 1. Setup & Unit Tests
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

### 2. Stage-1 Training (100% Frozen RCAN + SSASR v3 on `DIV2K_train`)
Place official `RCAN_BIX4.pt` at `weights/RCAN_BIX4.pt` and DIV2K pairs under `data/DIV2K/`:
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

### 3. Stage-2 Joint Fine-Tuning (`RG 8–9` + `body.10` + `tail` + `SSASR v3`)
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

### 4. Benchmark Evaluation & Visual Comparisons
```bash
.venv/bin/python -m ssasr.evaluate \
  --checkpoint checkpoints/ssasr_v3_final_best.pt \
  --benchmarks Set5 Set14 BSD100 \
  --report-name eval_ssasr_v3_final \
  --save-visuals
```

---

## Author

**Tyler Malka** — [github.com/EviLore](https://github.com/EviLore)
