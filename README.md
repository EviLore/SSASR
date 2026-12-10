# SSASR — Self-Supervised Attention for Super-Resolution

**SSASR** augments a **100% frozen** pretrained Residual Channel Attention Network (**RCAN x4**, 15.6M parameters) with a lightweight **Multi-Scale Spatial-Channel Self-Supervised Attention** adapter (**476.9K trainable parameters — 2.97% of the total model**) that consistently improves both **Y-PSNR** and **Y-SSIM** over the official ECCV 2018 `RCAN_BIX4` baseline across held-out super-resolution benchmarks (`Set5`, `Set14`, `BSD100`).

---

## Summary of Validated Results (x4 Super-Resolution)

Evaluated strictly on held-out official MATLAB-bicubic paired benchmarks (`Set5`, `Set14`, `BSD100` — **119 unseen images** never touched during training or validation). Metrics follow the official ECCV 2018 RCAN / BasicSR protocol (quantized `[0, 255]` RGB → ITU-R BT.601 Y-channel, `scale=4` border shave).

### Main Benchmark Comparison (Frozen Official `RCAN_BIX4` vs. `SSASR v2.1`)

| Benchmark | N | Official RCAN Y-PSNR | **SSASR v2.1 Y-PSNR** | **Δ PSNR** | PSNR Wins | PSNR p-value (t-test / Wilcoxon) | Official RCAN Y-SSIM | **SSASR v2.1 Y-SSIM** | **Δ SSIM** | SSIM Wins | SSIM p-value (t-test) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Set5** | 5 | 32.6509 dB | **32.6535 dB** | **+0.0027 dB** | 4 / 5 | `1.75e-1` / `3.12e-1` | 0.9003 | **0.9005** | **+0.00016** | 3 / 5 | `1.96e-1` |
| **Set14** | 14 | 28.8558 dB | **28.8658 dB** | **+0.0100 dB** | **13 / 14** | **`1.96e-3`** / **`1.22e-3`** | 0.7885 | **0.7889** | **+0.00043** | **11 / 14** | **`5.48e-3`** |
| **BSD100** | 100 | 27.7495 dB | **27.7591 dB** | **+0.0096 dB** | **91 / 100** | **`8.27e-17`** / **`4.24e-16`** | 0.7432 | **0.7437** | **+0.00052** | **97 / 100** | **`1.46e-24`** |
| **Pooled All** | **119** | **28.0856 dB** | **28.0949 dB** | **+0.0093 dB** | **108 / 119 (90.8%)** | **`2.46e-19`** / **`1.49e-18`** | **0.7551** | **0.7556** | **+0.00049** | **111 / 119 (93.3%)** | **`3.52e-26`** |

### Diagnostic & Ablation Study

| Model Variant | Set5 Y-PSNR / SSIM | Set14 Y-PSNR / SSIM | BSD100 Y-PSNR / SSIM | Notes |
|---|---:|---:|---:|---|
| Legacy notebook buggy RCAN wrapper | 26.8401 / 0.7125 | 25.1207 / 0.6227 | 25.1639 / 0.5913 | Missing `sub_mean`/`add_mean` + `[0, 1]` scaling bug |
| Legacy v1 untrained attention (on fixed RCAN) | 31.5011 / 0.8876 | 28.0838 / 0.7777 | 27.3709 / 0.7355 | Random multiplicative scaling hurts RCAN by `-0.38` to `-1.15 dB` |
| **Official `RCAN_BIX4` baseline (fixed)** | 32.6509 / 0.9003 | 28.8558 / 0.7885 | 27.7495 / 0.7432 | Matches ECCV 2018 paper (`32.63` / `28.87` / `27.77`) |
| SSASR v2 (MSE-heavy, no cross-scale bridge) | 32.6531 / 0.9003 | 28.8659 / 0.7884 | 27.7585 / 0.7431 | `w_mse=5.0`, no SSIM loss → +PSNR (`114/119`), slight -SSIM |
| **SSASR v2.1 (Full — Cross-Scale + SSIM/SS)** | **32.6535 / 0.9005** | **28.8658 / 0.7889** | **27.7591 / 0.7437** | **Improves BOTH Y-PSNR (`108/119`) & Y-SSIM (`111/119`)** |

![Benchmark Summary](results/benchmark_summary.png)

### Visual & Attention Map Comparisons

The self-supervised spatial attention map locks onto high-frequency edges, wing veins, and complex textures while suppressing flat regions, focusing refinement where RCAN's linear upsampler tail loses detail:

![Set14 Baboon Comparison](results/visuals/Set14_img_001.png)
![Set5 Butterfly Comparison](results/visuals/Set5_img_003.png)

---

## What Changed from the Original Prototype

An audit of the original Colab notebook (`final_project_main_notebook_v2_1 (1).py`) uncovered three root flaws that have now been fixed:

1. **Fixed Official RCAN Wrapper (`ssasr/models/rcan.py`)**: The original `RCANFeatureExtractor` omitted `sub_mean` and `add_mean` and divided inputs by `255.0` despite `RCAN_BIX4.pt` expecting `[0, 255]` RGB values (`sub_mean.bias = [-114.44, -111.46, -103.02]`), costing 3.7–5.8 dB. The standalone `RCAN` and `RCANFeatureExtractor` now load `RCAN_BIX4.pt` with `strict=True` and reproduce the published ECCV 2018 numbers.
2. **Actual Training & Leak-Free Evaluation (`ssasr/train.py`, `ssasr/evaluate.py`)**: The original notebook's final `evaluate_for_paper()` evaluated randomly initialized attention weights without training. SSASR is now trained on `DIV2K_valid` images `0801–0890` (unseen by RCAN), validated on `0891–0900` for checkpoint selection, and strictly evaluated on held-out `Set5`, `Set14`, and `BSD100`.
3. **Upgraded Architecture (`ssasr/models/attention.py`)**:
   - **Multi-Level Feature Tapping**: Fuses `head`, intermediate Residual Groups (`RG 3`, `RG 6`), and final `body` features with per-level `GroupNorm` to handle RCAN's large `[0, 255]` feature scale variance.
   - **Multi-Scale Spatial-Channel Attention**: Parallel `3×3`, `5×5`, and `7×7` receptive-field spatial attention heads with learnable `head_scales` + dual `AvgPool`/`MaxPool` channel gating.
   - **Cross-Scale Attention-Guided HR Refiner**: Bypasses frozen `RCAN.tail`'s purely linear upsampler (`act=False`) using upsampled LR context features gated by the learned spatial attention map.
   - **Exact Zero-Initialized Identity Startup**: Guaranteed `0.00e+00` output difference from official RCAN at step 0.
   - **Self-Supervised + Structural Objective (`ssasr/losses.py`)**: Combines Charbonnier + calibrated MSE + differentiable Y-SSIM + edge-gradient loss with pure self-supervised **downscale cycle-consistency** (`bicubic_down(SR) ≈ LR`), **LR Sobel edge-difficulty attention alignment**, and spatial TV smoothness.

---

## Project Structure

```text
SSASR/
├── pyproject.toml
├── ssasr/
│   ├── models/
│   │   ├── rcan.py          # Exact official RCAN + multi-level feature extractor
│   │   └── attention.py     # SSASR v2.1 multi-scale attention + HR refiner (+ legacy v1)
│   ├── losses.py            # Charbonnier, MSE, Y-SSIM, gradient, cycle & self-sup difficulty losses
│   ├── data.py              # Paired benchmark & DIV2K patch datasets with 8x augmentation
│   ├── metrics.py           # Official Y-PSNR, Y-SSIM, paired t-test & Wilcoxon tests
│   ├── train.py             # Fast cached-feature MPS/CUDA/CPU training CLI with EMA
│   ├── evaluate.py          # Full benchmark evaluation + 5-panel visual comparison generator
│   └── plot_summary.py      # Generates results/benchmark_summary.png
├── tests/
│   └── test_ssasr.py        # Unit tests (identity init, gradient flow, frozen base, metrics, losses)
├── results/                 # Saved JSON benchmark reports, summary plot, and visual comparisons
└── (legacy Colab notebooks & PDF preserved from original coursework)
```

---

## Quickstart

### 1. Environment Setup
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

### 2. Run Unit Tests
```bash
.venv/bin/pytest -v
```

### 3. Train SSASR v2.1 (Frozen RCAN)
Place official `RCAN_BIX4.pt` in `weights/RCAN_BIX4.pt` and `DIV2K_valid` in `data/DIV2K/`:
```bash
.venv/bin/python -m ssasr.train \
  --arch v2 --name v2_final \
  --rounds 2 --epochs-per-round 10 \
  --patches-per-image 20 --batch-size 16 --lr 4e-4
```

### 4. Evaluate on Held-Out Benchmarks
```bash
.venv/bin/python -m ssasr.evaluate \
  --checkpoint checkpoints/ssasr_v2_final_best.pt \
  --benchmarks Set5 Set14 BSD100 \
  --report-name eval_ssasr_v2_final \
  --save-visuals
```

---

## Author
Tyler Malka
