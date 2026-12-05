"""Layer-0 non-trainable physical-to-normalized affine normalization."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class FixedAffineNorm(nn.Module):
    """仅由训练集拟合的不可训练首层归一化，零尺度列截断保护置为 1.0。"""

    def __init__(
        self,
        center: torch.Tensor,
        scale: torch.Tensor,
        eps_zero: float = 1e-12,
    ) -> None:
        super().__init__()
        center_t = torch.as_tensor(center, dtype=torch.float32).reshape(-1).clone()
        scale_t = torch.as_tensor(scale, dtype=torch.float32).reshape(-1).clone()
        if center_t.shape != scale_t.shape:
            raise ValueError(
                f"center shape {center_t.shape} must match scale shape {scale_t.shape}"
            )
        if center_t.ndim != 1 or center_t.numel() == 0:
            raise ValueError("center and scale must be non-empty 1-D tensors")

        center_t = torch.where(torch.isfinite(center_t), center_t, torch.zeros_like(center_t))
        bad_scale = (~torch.isfinite(scale_t)) | (scale_t.abs() <= eps_zero)
        scale_t = torch.where(bad_scale, torch.ones_like(scale_t), scale_t)

        self.register_buffer("center", center_t)
        self.register_buffer("scale", scale_t)
        self.eps_zero = float(eps_zero)

    def forward(self, x_phys: torch.Tensor) -> torch.Tensor:
        if x_phys.dtype != torch.float32:
            raise TypeError(f"FixedAffineNorm expects float32 input, got {x_phys.dtype}")
        return (x_phys - self.center) / self.scale

    @classmethod
    def from_data(
        cls,
        x_train: np.ndarray | torch.Tensor,
        mode: str = "robust",
        eps_zero: float = 1e-12,
    ) -> "FixedAffineNorm":
        """Fit center and scale strictly on training features using float64 precision."""
        if isinstance(x_train, torch.Tensor):
            arr = x_train.detach().cpu().numpy().astype(np.float64)
        else:
            arr = np.asarray(x_train, dtype=np.float64)

        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2-D array for x_train, got shape {arr.shape}")

        if mode == "standard":
            center = np.mean(arr, axis=0)
            scale = np.std(arr, axis=0, ddof=0)
        elif mode == "robust":
            center = np.median(arr, axis=0)
            q75, q25 = np.percentile(arr, [75.0, 25.0], axis=0)
            scale = q75 - q25
        else:
            raise ValueError(f"Unsupported normalization mode: {mode!r}")

        return cls(
            torch.from_numpy(center.astype(np.float32)),
            torch.from_numpy(scale.astype(np.float32)),
            eps_zero=eps_zero,
        )
