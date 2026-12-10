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


class WindowAttentionBlock(nn.Module):
    """SwinIR-style (Shifted-)Window Multi-Head Self-Attention + Depthwise FFN.

    Gives RCAN true non-local spatial self-similarity matching across textures
    and repeating structures while supporting arbitrary HxW via reflect padding.
    """

    def __init__(
        self,
        dim: int = 96,
        num_heads: int = 4,
        window_size: int = 8,
        shift_size: int = 0,
        ffn_expansion: int = 2,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

        # Learnable 2D relative position bias table [(2*ws-1)^2, num_heads]
        ws = window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * ws - 1) * (2 * ws - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords_h = torch.arange(ws)
        coords_w = torch.arange(ws)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # [2, ws, ws]
        coords_flat = coords.flatten(1)  # [2, ws*ws]
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # [2, N, N]
        rel = rel.permute(1, 2, 0).contiguous()  # [N, N, 2]
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        rel_idx = rel.sum(-1)  # [N, N]
        self.register_buffer("relative_position_index", rel_idx, persistent=False)

        # Depthwise-enhanced FFN (Restormer / SwinIR style)
        hidden = dim * ffn_expansion
        self.norm2 = nn.GroupNorm(8 if dim % 8 == 0 else 4, dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, dim, kernel_size=1),
        )

    def _compute_shift_mask(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        ws = self.window_size
        ss = self.shift_size
        img_mask = torch.zeros((1, h, w, 1), device=device, dtype=torch.int64)
        h_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        w_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        cnt = 0
        for hs in h_slices:
            for ws_s in w_slices:
                img_mask[:, hs, ws_s, :] = cnt
                cnt += 1
        mask_windows = (
            img_mask.view(1, h // ws, ws, w // ws, ws, 1)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(-1, ws * ws)
        )
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        return attn_mask.to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_pad = x
        _, _, hp, wp = x_pad.shape

        # [B, H', W', C]
        shortcut = x_pad
        t = x_pad.permute(0, 2, 3, 1).contiguous()
        t = self.norm1(t)

        use_shift = self.shift_size > 0 and hp > ws and wp > ws
        if use_shift:
            t = torch.roll(t, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        # Partition into non-overlapping [B * nW, ws*ws, C] windows
        nh, nw = hp // ws, wp // ws
        windows = (
            t.view(b, nh, ws, nw, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(b * nh * nw, ws * ws, c)
        )

        # QKV projection -> [B*nW, num_heads, N, head_dim]
        n = ws * ws
        qkv = self.qkv(windows).reshape(b * nh * nw, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Relative position bias [1, num_heads, N, N]
        rel_bias = (
            self.relative_position_bias_table[self.relative_position_index.view(-1)]
            .view(n, n, self.num_heads)
            .permute(2, 0, 1)
            .contiguous()
            .unsqueeze(0)
        )

        if use_shift:
            shift_mask = self._compute_shift_mask(hp, wp, x.device, q.dtype)  # [nW, N, N]
            # Broadcast [B, nW, num_heads, N, N] -> [B*nW, num_heads, N, N]
            n_win = nh * nw
            attn_bias = rel_bias.unsqueeze(0) + shift_mask.unsqueeze(0).unsqueeze(2)
            attn_bias = attn_bias.expand(b, n_win, self.num_heads, n, n).reshape(
                b * n_win, self.num_heads, n, n
            )
        else:
            attn_bias = rel_bias

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(b * nh * nw, n, c)
        out = self.proj(out)

        # Merge windows back to [B, H', W', C]
        out = (
            out.view(b, nh, nw, ws, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(b, hp, wp, c)
        )
        if use_shift:
            out = torch.roll(out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        out = shortcut + out.permute(0, 3, 1, 2).contiguous()
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :h, :w]

        # Depthwise-enhanced FFN residual
        out = out + self.ffn(self.norm2(out))
        return out


class SSASRv3Attention(nn.Module):
    """SSASR v3: Hybrid Multi-Scale Spatial-Channel + Shifted-Window Self-Attention.

    Upgrades over v2:
    1. Wider 96-channel fused representation across multi-level RCAN features.
    2. Interleaved Multi-Scale Depthwise Residual Blocks (`3x3`, `5x5`, `7x7` RF)
       and Shifted-Window Multi-Head Self-Attention (W-MSA + SW-MSA, 8x8 windows)
       to capture non-local texture self-similarity that RCAN lacks.
    3. Upgraded Cross-Scale Attention-Guided HR Refiner (`hr_channels=24`,
       `lr_ctx_channels=16`) gated by the learned self-supervised spatial attention map.
    4. Exact zero-initialized identity startup (0.00 dB diff from RCAN at step 0).
    """

    def __init__(
        self,
        in_channels: int = 64,
        num_levels: int = 4,
        hidden_channels: int = 96,
        window_size: int = 8,
        num_heads: int = 4,
        use_hr_refiner: bool = True,
        hr_channels: int = 24,
        lr_ctx_channels: int = 16,
        feature_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_levels = num_levels
        self.use_hr_refiner = use_hr_refiner
        self.feature_scale = feature_scale

        groups = 8 if in_channels % 8 == 0 else 4
        self.level_norms = nn.ModuleList(
            [nn.GroupNorm(groups, in_channels) for _ in range(num_levels)]
        )
        self.level_fuse = nn.Sequential(
            nn.Conv2d(in_channels * num_levels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

        # Multi-scale spatial attention heads (3x3, 5x5, 7x7)
        self.spatial_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden_channels, hidden_channels // 2, k, padding=k // 2),
                    nn.GELU(),
                    nn.Conv2d(hidden_channels // 2, 1, 1),
                )
                for k in (3, 5, 7)
            ]
        )
        self.head_scales = nn.Parameter(torch.tensor([0.5, 0.3, 0.2]))

        # Channel gate for multiplicative modulation
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_channels, hidden_channels // 4, 1),
            nn.GELU(),
            nn.Conv2d(hidden_channels // 4, in_channels, 1),
            nn.Tanh(),
        )
        self.mod_alpha = nn.Parameter(torch.zeros(1))

        # Hybrid Multi-Scale Conv + Shifted-Window Self-Attention trunk
        self.refine_blocks = nn.Sequential(
            MultiScaleDepthwiseBlock(hidden_channels),
            WindowAttentionBlock(
                dim=hidden_channels,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0,
            ),
            MultiScaleDepthwiseBlock(hidden_channels),
            WindowAttentionBlock(
                dim=hidden_channels,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=window_size // 2,
            ),
            MultiScaleDepthwiseBlock(hidden_channels),
        )

        self.delta_proj = nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

        self.hr_refiner = (
            AttentionGuidedHRRefiner(
                channels=hr_channels,
                lr_ctx_channels=lr_ctx_channels,
                lr_in_channels=hidden_channels,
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
        attention_map = torch.sigmoid(raw_spatial)
        centered_spatial = 2.0 * attention_map - 1.0

        c_gate = self.channel_gate(fused)
        modulated = body_feat * (1.0 + self.mod_alpha * centered_spatial * c_gate)

        gated_fused = fused * (0.5 + attention_map)
        refined = self.refine_blocks(gated_fused)
        self._last_refined = refined
        delta_feat = self.delta_proj(refined) * self.feature_scale

        return modulated + delta_feat, attention_map, head_maps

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

    def forward_from_prefix(
        self,
        head_feat: torch.Tensor,
        tapped_feats: Sequence[torch.Tensor],
        split_feat: torch.Tensor,
        split_group_idx: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Stage-2 joint fine-tuning path: cached frozen prefix -> trainable RCAN suffix -> SSASR -> tail."""
        body_feat = self.rcan.forward_suffix(split_feat, split_group_idx=split_group_idx)
        return self.forward_from_features(head_feat, tapped_feats, body_feat)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """End-to-end forward pass on [0, 255] LR RGB input."""
        if any(p.requires_grad for p in self.rcan.parameters()):
            head_feat, tapped_feats, body_feat = self.rcan.extract_features(x)
        else:
            with torch.no_grad():
                head_feat, tapped_feats, body_feat = self.rcan.extract_features(x)
        return self.forward_from_features(head_feat, tapped_feats, body_feat)
