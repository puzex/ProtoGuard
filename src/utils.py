"""Runtime configuration, deterministic seeding, and FP32 enforcement utilities."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def configure_runtime(max_threads: int = 8) -> torch.device:
    """Clamp CPU threads to [1, 10], enforce strict FP32 (no TF32/AMP), and return device."""
    clamped_threads = max(1, min(10, int(max_threads)))

    for env_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        existing = os.environ.get(env_var)
        if existing is not None:
            try:
                effective = max(1, min(clamped_threads, int(existing)))
            except ValueError:
                effective = clamped_threads
        else:
            effective = clamped_threads
        os.environ[env_var] = str(effective)

    effective_torch_threads = int(os.environ["OMP_NUM_THREADS"])
    torch.set_num_threads(effective_torch_threads)
    torch.set_default_dtype(torch.float32)

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def assert_fp32(*tensors: torch.Tensor, check_finite: bool = True) -> None:
    """Ensure all provided tensors are torch.float32 and optionally finite."""
    for idx, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor at index {idx}, got {type(tensor).__name__}")
        if tensor.dtype != torch.float32:
            raise TypeError(f"Expected torch.float32 at index {idx}, got {tensor.dtype}")
        if check_finite and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values detected in tensor at index {idx}")
