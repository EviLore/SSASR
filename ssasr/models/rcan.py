"""Official ECCV 2018 RCAN architecture and multi-level feature extractor.

Implements the exact state-dict-compatible Residual Channel Attention Network
(Zhang et al., ECCV 2018) with proper MeanShift normalization (`sub_mean` /
`add_mean`) on [0, 255] RGB tensors, plus multi-level intermediate Residual Group
feature extraction for SSASR.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn


def default_conv(
    in_channels: int, out_channels: int, kernel_size: int, bias: bool = True
) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        padding=kernel_size // 2,
        bias=bias,
    )


class MeanShift(nn.Conv2d):
    def __init__(
        self,
        rgb_range: float = 255.0,
        rgb_mean: tuple[float, float, float] = (0.4488, 0.4371, 0.4040),
        rgb_std: tuple[float, float, float] = (1.0, 1.0, 1.0),
        sign: int = -1,
    ) -> None:
        super().__init__(3, 3, kernel_size=1)
        std = torch.tensor(rgb_std, dtype=torch.float32)
        self.weight.data = torch.eye(3, dtype=torch.float32).view(3, 3, 1, 1)
        self.weight.data.div_(std.view(3, 1, 1, 1))
        self.bias.data = sign * rgb_range * torch.tensor(rgb_mean, dtype=torch.float32)
        self.bias.data.div_(std)
        self.requires_grad_(False)


class Upsampler(nn.Sequential):
    def __init__(
        self,
        scale: int,
        n_feats: int,
        bn: bool = False,
        act: str | bool = False,
        bias: bool = True,
    ) -> None:
        modules: list[nn.Module] = []
        if (scale & (scale - 1)) == 0:  # power of 2
            for _ in range(int(math.log2(scale))):
                modules.append(default_conv(n_feats, 4 * n_feats, 3, bias=bias))
                modules.append(nn.PixelShuffle(2))
                if bn:
                    modules.append(nn.BatchNorm2d(n_feats))
                if act == "relu":
                    modules.append(nn.ReLU(True))
                elif act == "prelu":
                    modules.append(nn.PReLU(n_feats))
        elif scale == 3:
            modules.append(default_conv(n_feats, 9 * n_feats, 3, bias=bias))
            modules.append(nn.PixelShuffle(3))
            if bn:
                modules.append(nn.BatchNorm2d(n_feats))
            if act == "relu":
                modules.append(nn.ReLU(True))
            elif act == "prelu":
                modules.append(nn.PReLU(n_feats))
        else:
            raise ValueError(f"Unsupported scale factor: {scale}")

        super().__init__(*modules)


class CALayer(nn.Module):
    """Channel Attention (CA) Layer."""

    def __init__(self, channel: int, reduction: int = 16) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


class RCAB(nn.Module):
    """Residual Channel Attention Block (RCAB)."""

    def __init__(
        self,
        n_feat: int,
        kernel_size: int = 3,
        reduction: int = 16,
        bias: bool = True,
        bn: bool = False,
        res_scale: float = 1.0,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        for i in range(2):
            modules.append(default_conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn:
                modules.append(nn.BatchNorm2d(n_feat))
            if i == 0:
                modules.append(nn.ReLU(True))
        modules.append(CALayer(n_feat, reduction))
        self.body = nn.Sequential(*modules)
        self.res_scale = res_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.body(x)
        if self.res_scale != 1.0:
            res = res * self.res_scale
        return res + x


class ResidualGroup(nn.Module):
    """Residual Group (RG)."""

    def __init__(
        self,
        n_feat: int,
        kernel_size: int = 3,
        reduction: int = 16,
        res_scale: float = 1.0,
        n_resblocks: int = 20,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = [
            RCAB(n_feat, kernel_size, reduction, bias=True, bn=False, res_scale=res_scale)
            for _ in range(n_resblocks)
        ]
        modules.append(default_conv(n_feat, n_feat, kernel_size))
        self.body = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + x


class RCAN(nn.Module):
    """Residual Channel Attention Network (ECCV 2018)."""

    def __init__(
        self,
        scale: int = 4,
        n_resgroups: int = 10,
        n_resblocks: int = 20,
        n_feats: int = 64,
        reduction: int = 16,
        rgb_range: float = 255.0,
        n_colors: int = 3,
        res_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.n_resgroups = n_resgroups
        self.n_feats = n_feats
        self.rgb_range = rgb_range

        self.sub_mean = MeanShift(rgb_range=rgb_range, sign=-1)
        self.head = nn.Sequential(default_conv(n_colors, n_feats, 3))

        body_modules: list[nn.Module] = [
            ResidualGroup(
                n_feat=n_feats,
                kernel_size=3,
                reduction=reduction,
                res_scale=res_scale,
                n_resblocks=n_resblocks,
            )
            for _ in range(n_resgroups)
        ]
        body_modules.append(default_conv(n_feats, n_feats, 3))
        self.body = nn.Sequential(*body_modules)

        self.tail = nn.Sequential(
            Upsampler(scale=scale, n_feats=n_feats, act=False),
            default_conv(n_feats, n_colors, 3),
        )
        self.add_mean = MeanShift(rgb_range=rgb_range, sign=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sub_mean(x)
        x = self.head(x)
        res = self.body(x)
        res = res + x
        x = self.tail(res)
        x = self.add_mean(x)
        return x


class RCANFeatureExtractor(nn.Module):
    """RCAN wrapper exposing multi-level intermediate features while preserving
    exact official `sub_mean` / `add_mean` normalization on [0, 255] inputs.
    """

    def __init__(
        self,
        rcan_model: RCAN,
        tap_groups: Sequence[int] = (3, 6),
    ) -> None:
        super().__init__()
        self.rcan = rcan_model
        self.tap_groups = tuple(tap_groups)

    def extract_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Extract head, selected intermediate ResidualGroup, and final body features.

        Args:
            x: LR RGB tensor in [0, 255] with shape [B, 3, H, W].

        Returns:
            head_feat: Output of `head(sub_mean(x))` [B, 64, H, W].
            tapped_feats: List of intermediate ResidualGroup outputs [B, 64, H, W].
            body_feat: Output of full `body` [B, 64, H, W].
        """
        x = self.rcan.sub_mean(x)
        head_feat = self.rcan.head(x)

        cur = head_feat
        tapped_feats: list[torch.Tensor] = []
        tap_set = set(self.tap_groups)
        for idx, module in enumerate(self.rcan.body):
            cur = module(cur)
            if idx in tap_set:
                tapped_feats.append(cur)

        body_feat = cur
        return head_feat, tapped_feats, body_feat

    def complete_sr(
        self, head_feat: torch.Tensor, body_feat: torch.Tensor
    ) -> torch.Tensor:
        """Complete super-resolution from head and (modulated) body features."""
        x = body_feat + head_feat
        x = self.rcan.tail(x)
        x = self.rcan.add_mean(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        head_feat, _, body_feat = self.extract_features(x)
        return self.complete_sr(head_feat, body_feat)


def load_rcan(
    weights_path: str | Path,
    scale: int = 4,
    device: str | torch.device = "cpu",
    tap_groups: Sequence[int] = (3, 6),
    wrap: bool = True,
) -> RCANFeatureExtractor | RCAN:
    """Load official pretrained RCAN weights strictly."""
    model = RCAN(scale=scale)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    if wrap:
        wrapper = RCANFeatureExtractor(model, tap_groups=tap_groups)
        return wrapper.to(device)
    return model.to(device)
