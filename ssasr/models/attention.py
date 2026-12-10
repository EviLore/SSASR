"""SSASR Attention Modules.

Includes:
- `MultiScaleSelfSupervisedAttention` (SSASR v2): Per-level normalized multi-level
  feature fusion, multi-scale spatial attention (3x3, 5x5, 7x7 receptive fields
  with learnable head scales), dual spatial-channel modulation, attention-gated
  LR multi-scale residual refinement, and optional attention-guided HR detail
  refinement — all with exact zero-initialized identity startup.
- `AttentionAugmentedRCAN`: End-to-end frozen-RCAN + SSASR model supporting both
  end-to-end forward and fast cached-feature training.
- `LegacySelfSupervisedAttention`: Original notebook's final attention module,
  kept for reproducible head-to-head ablation.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rcan import RCANFeatureExtractor


class MultiScaleDepthwiseBlock(nn.Module):
    """Compact multi-scale spatial-channel attention residual block (3x3, 5x5, 7x7 RF)."""

    def __init__(self, channels: int = 64, reduction: int = 8) -> None:
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw5 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels)
        self.dw7 = nn.Conv2d(channels, channels, 3, padding=3, dilation=3, groups=channels)
        self.pw_fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        mid = max(channels // reduction, 8)
        self.ca_fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1),
        )
        self.sa_conv = nn.Conv2d(2, 1, kernel_size=5, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = torch.cat([self.dw3(x), self.dw5(x), self.dw7(x)], dim=1)
        feat = self.pw_fuse(ms)

        avg_c = self.ca_fc(F.adaptive_avg_pool2d(feat, 1))
        max_c = self.ca_fc(F.adaptive_max_pool2d(feat, 1))
        feat = feat * torch.sigmoid(avg_c + max_c)

        avg_s = feat.mean(dim=1, keepdim=True)
        max_s = feat.amax(dim=1, keepdim=True)
        feat = feat * torch.sigmoid(self.sa_conv(torch.cat([avg_s, max_s], dim=1)))

        return x + feat


class AttentionGuidedHRRefiner(nn.Module):
    """Lightweight nonlinear HR detail refiner guided by learned spatial attention
    and a cross-scale feature bridge from the multi-level LR attention trunk.

    RCAN's upsampler tail (`Upsampler(act=False)`) is purely linear; this compact
    residual refiner uses both the upsampled SSASR spatial attention map and deep
    LR context features to sharpen high-frequency edges and suppress ringing.
    """

    def __init__(
        self,
        channels: int = 20,
        lr_ctx_channels: int = 12,
        lr_in_channels: int = 64,
        residual_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.residual_scale = residual_scale
        self.lr_ctx_proj = nn.Sequential(
            nn.Conv2d(lr_in_channels, lr_ctx_channels, kernel_size=1),
            nn.GELU(),
        )
        in_ch = 3 + 1 + lr_ctx_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
        )
        self.out_conv = nn.Conv2d(channels, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(
        self,
        sr_255: torch.Tensor,
        attn_lr: torch.Tensor,
        lr_refined: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hr_hw = sr_255.shape[-2:]
        attn_hr = F.interpolate(attn_lr, size=hr_hw, mode="bilinear", align_corners=False)
        sr_norm = (sr_255 / 255.0) - 0.5
        if lr_refined is not None:
            ctx = F.interpolate(
                self.lr_ctx_proj(lr_refined), size=hr_hw, mode="bilinear", align_corners=False
            )
            inp = torch.cat([sr_norm, attn_hr, ctx], dim=1)
        else:
            zeros = sr_norm.new_zeros(sr_norm.shape[0], self.lr_ctx_proj[0].out_channels, *hr_hw)
            inp = torch.cat([sr_norm, attn_hr, zeros], dim=1)
        feat = self.net(inp)
        # Gate HR residual by learned spatial attention map
        delta_rgb = self.out_conv(feat) * (0.25 + attn_hr) * self.residual_scale
        return sr_255 + delta_rgb


class MultiScaleSelfSupervisedAttention(nn.Module):
    """SSASR v2: Multi-Level Multi-Scale Spatial-Channel Attention + Gated Refinement.

    Key upgrades over v1:
    1. Per-level GroupNorm normalization handling RCAN's [0, 255] feature scales
       (where head std ~19 and body std ~8).
    2. Multi-level RCAN feature fusion (head + intermediate RGs + body).
    3. Multi-scale spatial attention heads (3x3, 5x5, 7x7 receptive fields) with
       learnable `head_scales` producing an interpretable [0, 1] attention map.
    4. Dual spatial-channel multiplicative modulation + attention-gated LR
       multi-scale residual refinement + optional HR attention-guided refinement.
    5. Exact identity initialization (0.00 dB difference from official RCAN at step 0).
    """

    def __init__(
        self,
        in_channels: int = 64,
        num_levels: int = 4,
        num_refine_blocks: int = 4,
        hidden_channels: int = 64,
        use_hr_refiner: bool = True,
        hr_channels: int = 16,
        feature_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_levels = num_levels
        self.use_hr_refiner = use_hr_refiner
        self.feature_scale = feature_scale

        # Normalize each RCAN feature level to zero-mean unit-variance before fusion
        groups = 8 if in_channels % 8 == 0 else 4
        self.level_norms = nn.ModuleList(
            [nn.GroupNorm(groups, in_channels) for _ in range(num_levels)]
        )

        # Fuse multi-level RCAN features (head, rg_3, rg_6, body)
        self.level_fuse = nn.Sequential(
            nn.Conv2d(in_channels * num_levels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

        # Three spatial attention heads with 3x3, 5x5, and 7x7 receptive fields
        self.spatial_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(hidden_channels // 2, 1, 1),
                ),
                nn.Sequential(
                    nn.Conv2d(hidden_channels, hidden_channels // 2, 5, padding=2),
                    nn.GELU(),
                    nn.Conv2d(hidden_channels // 2, 1, 1),
                ),
                nn.Sequential(
                    nn.Conv2d(hidden_channels, hidden_channels // 2, 7, padding=3),
                    nn.GELU(),
                    nn.Conv2d(hidden_channels // 2, 1, 1),
                ),
            ]
        )
        self.head_scales = nn.Parameter(torch.tensor([0.5, 0.3, 0.2]))

        # Channel gate for spatial-channel multiplicative modulation
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_channels, hidden_channels // 4, 1),
            nn.GELU(),
            nn.Conv2d(hidden_channels // 4, in_channels, 1),
            nn.Tanh(),
        )
        self.mod_alpha = nn.Parameter(torch.zeros(1))

        # Attention-gated multi-scale LR refinement trunk
        self.refine_blocks = nn.Sequential(
            *[MultiScaleDepthwiseBlock(hidden_channels) for _ in range(num_refine_blocks)]
        )
        self.delta_proj = nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

        # Optional HR attention-guided residual detail refiner
        self.hr_refiner = (
            AttentionGuidedHRRefiner(
                channels=hr_channels, lr_in_channels=hidden_channels
            )
            if use_hr_refiner
            else None
        )
        self._last_refined: torch.Tensor | None = None

    def forward(
        self,
        body_feat: torch.Tensor,
        multi_level_feats: Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        normed = [norm(f) for norm, f in zip(self.level_norms, multi_level_feats)]
        fused = self.level_fuse(torch.cat(normed, dim=1))

        head_maps = [head(fused) for head in self.spatial_heads]
        raw_spatial = sum(m * s for m, s in zip(head_maps, self.head_scales))
        attention_map = torch.sigmoid(raw_spatial)  # [B, 1, H, W] in (0, 1)
        centered_spatial = 2.0 * attention_map - 1.0  # [-1, 1]

        # Dual spatial-channel multiplicative modulation
        c_gate = self.channel_gate(fused)
        modulated = body_feat * (1.0 + self.mod_alpha * centered_spatial * c_gate)

        # Attention-gated multi-scale residual feature refinement (scaled to RCAN feature range)
        gated_fused = fused * (0.5 + attention_map)
        refined = self.refine_blocks(gated_fused)
        self._last_refined = refined
        delta_feat = self.delta_proj(refined) * self.feature_scale

        out = modulated + delta_feat
        return out, attention_map, head_maps

    def refine_hr(self, sr_255: torch.Tensor, attention_map: torch.Tensor) -> torch.Tensor:
        if self.hr_refiner is None:
            return sr_255
        out = self.hr_refiner(sr_255, attention_map, lr_refined=self._last_refined)
        self._last_refined = None
        return out


class LegacySelfSupervisedAttention(nn.Module):
    """Exact architecture from the original notebook's final `evaluate_for_paper()`."""

    def __init__(self, in_channels: int = 64) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.feat_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 4, 3, padding=1),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_channels * 4, in_channels * 4, 3, padding=1),
            nn.LeakyReLU(0.2, True),
        )
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels * 4, in_channels * 2, k, padding=k // 2),
                    nn.LeakyReLU(0.2, True),
                    nn.Conv2d(in_channels * 2, in_channels, 3, padding=1),
                    nn.LeakyReLU(0.2, True),
                    nn.Conv2d(in_channels, 1, 1),
                    nn.Tanh(),
                )
                for k in (3, 5, 7)
            ]
        )
        self.head_scales = nn.Parameter(torch.tensor([1.0, 0.7, 0.4]))
        self.base_attention = nn.Parameter(torch.tensor(1.0))

    def forward(
        self, body_feat: torch.Tensor, multi_level_feats: Sequence[torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        feat = self.feat_conv(body_feat)
        head_maps = [head(feat) for head in self.heads]
        attention = self.base_attention + sum(
            m * s for m, s in zip(head_maps, self.head_scales)
        )
        attention = attention.clamp(0.5, 2.0)
        return body_feat * attention, attention, head_maps


class AttentionAugmentedRCAN(nn.Module):
    """Frozen pretrained RCAN augmented with SSASR attention module."""

    def __init__(
        self,
        base_rcan: RCANFeatureExtractor,
        attention_net: nn.Module | None = None,
        freeze_base: bool = True,
        num_refine_blocks: int = 4,
        use_hr_refiner: bool = True,
    ) -> None:
        super().__init__()
        self.rcan = base_rcan
        num_levels = 2 + len(base_rcan.tap_groups)
        self.attention_net = (
            attention_net
            if attention_net is not None
            else MultiScaleSelfSupervisedAttention(
                in_channels=base_rcan.rcan.n_feats,
                num_levels=num_levels,
                num_refine_blocks=num_refine_blocks,
                use_hr_refiner=use_hr_refiner,
            )
        )
        if freeze_base:
            for p in self.rcan.parameters():
                p.requires_grad = False
            self.rcan.eval()

    def train(self, mode: bool = True) -> "AttentionAugmentedRCAN":
        super().train(mode)
        self.rcan.eval()
        return self

    def forward_from_features(
        self,
        head_feat: torch.Tensor,
        tapped_feats: Sequence[torch.Tensor],
        body_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Fast forward path from pre-extracted frozen RCAN features."""
        multi_level = [head_feat, *tapped_feats, body_feat]
        enhanced_body, attention_map, head_maps = self.attention_net(
            body_feat, multi_level
        )
        sr_output = self.rcan.complete_sr(head_feat, enhanced_body)
        if hasattr(self.attention_net, "refine_hr"):
            sr_output = self.attention_net.refine_hr(sr_output, attention_map)
        return sr_output, attention_map, head_maps

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """End-to-end forward pass on [0, 255] LR RGB input."""
        with torch.no_grad():
            head_feat, tapped_feats, body_feat = self.rcan.extract_features(x)
        return self.forward_from_features(head_feat, tapped_feats, body_feat)
