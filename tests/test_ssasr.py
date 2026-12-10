"""Unit tests for the SSASR package."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ssasr.losses import SSASRLoss, compute_self_supervised_difficulty_map
from ssasr.metrics import calc_psnr, calc_ssim, paired_significance
from ssasr.models import (
    AttentionAugmentedRCAN,
    LegacySelfSupervisedAttention,
    MultiScaleSelfSupervisedAttention,
    RCAN,
    RCANFeatureExtractor,
    SSASRv3Attention,
)


def _tiny_rcan() -> RCAN:
    return RCAN(scale=4, n_resgroups=4, n_resblocks=2, n_feats=16, reduction=4)


def test_rcan_feature_extractor_matches_rcan_exact() -> None:
    torch.manual_seed(0)
    rcan = _tiny_rcan().eval()
    extractor = RCANFeatureExtractor(rcan, tap_groups=(1, 2)).eval()

    x = torch.rand(1, 3, 16, 16) * 255.0
    with torch.no_grad():
        y_raw = rcan(x)
        y_wrap = extractor(x)
        head_f, taps, body_f = extractor.extract_features(x)
        y_split = extractor.complete_sr(head_f, body_f)

    assert len(taps) == 2
    assert y_raw.shape == (1, 3, 64, 64)
    assert torch.allclose(y_raw, y_wrap, atol=1e-4)
    assert torch.allclose(y_raw, y_split, atol=1e-4)


def test_ssasr_v2_identity_initialization() -> None:
    torch.manual_seed(0)
    rcan = _tiny_rcan().eval()
    extractor = RCANFeatureExtractor(rcan, tap_groups=(1, 2)).eval()
    attn = MultiScaleSelfSupervisedAttention(
        in_channels=16, num_levels=4, num_refine_blocks=2, hidden_channels=16
    )
    model = AttentionAugmentedRCAN(extractor, attention_net=attn, freeze_base=True).eval()

    x = torch.rand(2, 3, 12, 12) * 255.0
    with torch.no_grad():
        y_base = extractor(x)
        y_ssasr, attn_map, head_maps = model(x)

    assert y_ssasr.shape == (2, 3, 48, 48)
    assert attn_map.shape == (2, 1, 12, 12)
    assert len(head_maps) == 3
    assert attn_map.min() >= 0.0 and attn_map.max() <= 1.0
    assert torch.allclose(y_base, y_ssasr, atol=1e-4)


def test_ssasr_v2_gradient_flow_and_frozen_rcan() -> None:
    torch.manual_seed(1)
    rcan = _tiny_rcan().eval()
    extractor = RCANFeatureExtractor(rcan, tap_groups=(1, 2))
    attn = MultiScaleSelfSupervisedAttention(
        in_channels=16, num_levels=4, num_refine_blocks=2, hidden_channels=16
    )
    model = AttentionAugmentedRCAN(extractor, attention_net=attn, freeze_base=True)
    model.train()

    # Frozen base must have requires_grad=False and remain in eval mode
    assert all(not p.requires_grad for p in model.rcan.parameters())
    assert not model.rcan.training

    lr = torch.rand(2, 3, 12, 12) * 255.0
    hr = torch.rand(2, 3, 48, 48) * 255.0
    sr, attn_map, _ = model(lr)

    criterion = SSASRLoss()
    loss, metrics = criterion(sr, hr, lr, attn_map)
    assert torch.isfinite(loss)
    assert all(np.isfinite(v) for v in metrics.values())

    loss.backward()
    assert model.attention_net.delta_proj.weight.grad is not None
    assert model.attention_net.mod_alpha.grad is not None
    assert model.attention_net.head_scales.grad is not None
    assert model.attention_net.delta_proj.weight.grad.abs().sum() > 0


def test_legacy_attention_shape_and_range() -> None:
    attn = LegacySelfSupervisedAttention(in_channels=16)
    feat = torch.randn(1, 16, 10, 10)
    out, attn_map, heads = attn(feat)
    assert out.shape == feat.shape
    assert attn_map.shape == (1, 1, 10, 10)
    assert len(heads) == 3
    assert attn_map.min() >= 0.5 and attn_map.max() <= 2.0


def test_self_supervised_difficulty_map_range() -> None:
    lr = torch.zeros(2, 3, 24, 24)
    lr[:, :, :, 12:] = 255.0  # crisp vertical edge
    dmap = compute_self_supervised_difficulty_map(lr)
    assert dmap.shape == (2, 1, 24, 24)
    assert dmap.min() >= 0.0 and dmap.max() <= 1.0
    # Edge region should have higher difficulty than flat region
    assert dmap[:, :, :, 11:13].mean() > dmap[:, :, :, :4].mean()


def test_metrics_psnr_ssim_and_stats() -> None:
    img = np.full((64, 64, 3), 128.0, dtype=np.float32)
    assert calc_psnr(img, img, scale=4) == float("inf")
    assert calc_ssim(img, img, scale=4) == pytest.approx(1.0, abs=1e-6)

    noisy = np.clip(img + 10.0, 0.0, 255.0)
    psnr = calc_psnr(noisy, img, scale=4, y_channel=False)
    expected = 10.0 * np.log10((255.0**2) / (10.0**2))
    assert psnr == pytest.approx(expected, abs=1e-4)

    base = [28.0, 29.0, 30.0, 31.0, 32.0]
    improved = [28.15, 29.12, 30.18, 31.10, 32.14]
    st = paired_significance(base, improved)
    assert st.wins == 5
    assert st.mean_diff == pytest.approx(0.138, abs=1e-4)
    assert st.p_value_ttest < 0.001


def test_ssasr_v3_window_attention_arbitrary_size_and_identity() -> None:
    torch.manual_seed(0)
    rcan = _tiny_rcan().eval()
    extractor = RCANFeatureExtractor(rcan, tap_groups=(1, 2)).eval()
    attn = SSASRv3Attention(
        in_channels=16,
        num_levels=4,
        hidden_channels=32,
        window_size=8,
        num_heads=4,
        hr_channels=12,
        lr_ctx_channels=8,
    )
    model = AttentionAugmentedRCAN(extractor, attention_net=attn, freeze_base=True).eval()

    # Non-multiple of window_size=8 (13x17) tests reflect-padding & SW-MSA mask
    x = torch.rand(1, 3, 13, 17) * 255.0
    with torch.no_grad():
        y_base = extractor(x)
        y_v3, attn_map, head_maps = model(x)

    assert y_v3.shape == (1, 3, 52, 68)
    assert attn_map.shape == (1, 1, 13, 17)
    assert len(head_maps) == 3
    assert torch.allclose(y_base, y_v3, atol=1e-4)


def test_rcan_prefix_suffix_exact_and_stage2_gradients() -> None:
    torch.manual_seed(2)
    rcan = _tiny_rcan().eval()  # 4 resgroups -> split at 3 unfreezes last 1 group
    extractor = RCANFeatureExtractor(rcan, tap_groups=(1, 2)).eval()
    x = torch.rand(1, 3, 16, 16) * 255.0

    with torch.no_grad():
        h1, taps1, b1 = extractor.extract_features(x)
        h2, taps2, split_f = extractor.extract_prefix(x, split_group_idx=3)
        b2 = extractor.forward_suffix(split_f, split_group_idx=3)

    assert torch.allclose(h1, h2, atol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(taps1, taps2))
    assert torch.allclose(b1, b2, atol=1e-5)

    # Verify Stage-2 unfreezing sends gradients into RG 3 + tail + attention, NOT RG 0..2
    attn = SSASRv3Attention(
        in_channels=16, num_levels=4, hidden_channels=32, window_size=8, num_heads=4
    )
    model = AttentionAugmentedRCAN(extractor, attention_net=attn, freeze_base=True)
    unfrozen = model.rcan.set_unfrozen_tail(unfreeze_last_n_groups=1, unfreeze_tail=True)
    assert len(unfrozen) > 0
    assert all(not p.requires_grad for p in model.rcan.rcan.body[0].parameters())
    assert all(p.requires_grad for p in model.rcan.rcan.body[3].parameters())
    assert all(p.requires_grad for p in model.rcan.rcan.tail.parameters())

    hr = torch.rand(1, 3, 64, 64) * 255.0
    sr, attn_map, _ = model.forward_from_prefix(h2, taps2, split_f, split_group_idx=3)
    loss, _ = SSASRLoss()(sr, hr, x, attn_map)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.rcan.rcan.body[3].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.rcan.rcan.tail.parameters())
    assert model.attention_net.delta_proj.weight.grad.abs().sum() > 0
