"""Paired SR datasets for official benchmarks (Set5, Set14, BSD100) and DIV2K."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _load_rgb_tensor_255(path: Path) -> torch.Tensor:
    """Load RGB image as float32 tensor in [0, 255] with shape [3, H, W]."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)  # [H, W, 3] in [0, 255]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def discover_benchmark_pairs(
    benchmark_dir: str | Path, scale: int = 4
) -> list[tuple[Path, Path, str]]:
    """Discover paired (lr_path, hr_path, name) in standard `image_SRF_{scale}` layout."""
    root = Path(benchmark_dir)
    srf_dir = root / f"image_SRF_{scale}"
    if not srf_dir.exists():
        srf_dir = root

    hr_files = sorted(srf_dir.glob(f"*_SRF_{scale}_HR.png"))
    pairs: list[tuple[Path, Path, str]] = []
    for hr_path in hr_files:
        lr_name = hr_path.name.replace("_HR.png", "_LR.png")
        lr_path = hr_path.with_name(lr_name)
        if not lr_path.exists():
            raise FileNotFoundError(f"Missing paired LR image for {hr_path}: {lr_path}")
        name = hr_path.stem.replace(f"_SRF_{scale}_HR", "")
        pairs.append((lr_path, hr_path, name))

    if not pairs:
        raise RuntimeError(f"No *_SRF_{scale}_HR.png pairs found in {srf_dir}")
    return pairs


def discover_div2k_pairs(
    hr_dir: str | Path,
    lr_dir: str | Path,
    scale: int = 4,
    indices: range | list[int] | None = None,
) -> list[tuple[Path, Path, str]]:
    """Discover paired DIV2K (lr_path, hr_path, name) files."""
    hr_root = Path(hr_dir)
    lr_root = Path(lr_dir)
    hr_files = sorted(hr_root.glob("*.png"))
    if indices is not None:
        idx_set = set(indices)
        hr_files = [p for i, p in enumerate(hr_files) if i in idx_set]

    pairs: list[tuple[Path, Path, str]] = []
    for hr_path in hr_files:
        stem = hr_path.stem
        lr_path = lr_root / f"{stem}x{scale}.png"
        if not lr_path.exists():
            lr_path = lr_root / hr_path.name
        if not lr_path.exists():
            raise FileNotFoundError(f"Missing DIV2K LR image for {hr_path}")
        pairs.append((lr_path, hr_path, stem))
    if not pairs:
        raise RuntimeError(f"No DIV2K pairs found in {hr_root} / {lr_root}")
    return pairs


class PairedSRDataset(Dataset):
    """Full-image paired (LR, HR, name) dataset in [0, 255] float32 RGB."""

    def __init__(self, pairs: list[tuple[Path, Path, str]], scale: int = 4) -> None:
        self.pairs = pairs
        self.scale = scale

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        lr_path, hr_path, name = self.pairs[idx]
        lr = _load_rgb_tensor_255(lr_path)
        hr = _load_rgb_tensor_255(hr_path)
        # Ensure exact scale alignment
        _, h_lr, w_lr = lr.shape
        hr = hr[:, : h_lr * self.scale, : w_lr * self.scale]
        return lr, hr, name


class PatchSRDataset(Dataset):
    """Random/grid paired patch dataset with 8x geometric augmentation."""

    def __init__(
        self,
        pairs: list[tuple[Path, Path, str]],
        scale: int = 4,
        lr_patch_size: int = 48,
        patches_per_image: int = 32,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.scale = scale
        self.lr_patch_size = lr_patch_size
        self.augment = augment

        # Preload images into RAM (90 DIV2K valid images fit comfortably or load on demand)
        self.images: list[tuple[torch.Tensor, torch.Tensor]] = []
        for lr_path, hr_path, _ in pairs:
            lr = _load_rgb_tensor_255(lr_path)
            hr = _load_rgb_tensor_255(hr_path)
            _, h_lr, w_lr = lr.shape
            hr = hr[:, : h_lr * scale, : w_lr * scale]
            self.images.append((lr, hr))

        # Deterministic patch sampling table for reproducibility
        rng = random.Random(seed)
        self.samples: list[tuple[int, int, int, int]] = []
        for img_idx, (lr, _) in enumerate(self.images):
            _, h_lr, w_lr = lr.shape
            for _ in range(patches_per_image):
                top = rng.randint(0, h_lr - lr_patch_size)
                left = rng.randint(0, w_lr - lr_patch_size)
                aug_code = rng.randint(0, 7) if augment else 0
                self.samples.append((img_idx, top, left, aug_code))

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _apply_aug(t: torch.Tensor, aug_code: int) -> torch.Tensor:
        if aug_code & 1:
            t = torch.flip(t, dims=[2])
        if aug_code & 2:
            t = torch.flip(t, dims=[1])
        if aug_code & 4:
            t = t.transpose(1, 2)
        return t.contiguous()

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_idx, top, left, aug_code = self.samples[idx]
        lr, hr = self.images[img_idx]
        ps = self.lr_patch_size
        s = self.scale

        lr_patch = lr[:, top : top + ps, left : left + ps]
        hr_patch = hr[:, top * s : (top + ps) * s, left * s : (left + ps) * s]

        if aug_code != 0:
            lr_patch = self._apply_aug(lr_patch, aug_code)
            hr_patch = self._apply_aug(hr_patch, aug_code)

        return lr_patch, hr_patch
