"""CPU single-flow latency, GPU batch throughput, and model footprint benchmarks."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.models.lgbm_wrapper import LightGBMAdvClassifier


def count_model_size(model: Any) -> dict[str, Any]:
    """Return parameter counts for PyTorch models or tree/leaf counts for LightGBM."""
    if isinstance(model, LightGBMAdvClassifier):
        clf = model.model
        booster = getattr(clf, "booster_", None) if clf is not None else None
        if booster is not None:
            dump = booster.dump_model()
            trees = dump.get("tree_info", [])
            return {
                "kind": "gbdt",
                "n_trees": int(len(trees)),
                "n_leaves": int(sum(t.get("num_leaves", 0) for t in trees)),
            }
        return {"kind": "gbdt", "n_estimators": int(getattr(clf, "n_estimators", 0)) if clf is not None else 0}

    assert isinstance(model, nn.Module)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "kind": "neural",
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
    }


def benchmark_cpu_single_flow(
    model: Any,
    x_sample_np: np.ndarray,
    n_warmup: int = 200,
    n_iters: int = 2000,
) -> dict[str, float]:
    """Measure strict single-thread FP32 CPU batch_size=1 inference latency (ms)."""
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass

    x1_np = np.asarray(x_sample_np, dtype=np.float32).reshape(1, -1)
    lat_ms = np.empty(int(n_iters), dtype=np.float64)

    if isinstance(model, LightGBMAdvClassifier):
        clf = model.model
        orig_jobs = getattr(clf, "n_jobs", None) if clf is not None else None
        try:
            if clf is not None and hasattr(clf, "set_params"):
                clf.set_params(n_jobs=1)
            for _ in range(int(n_warmup)):
                model.predict_proba(x1_np)
            for i in range(int(n_iters)):
                t0 = time.perf_counter()
                model.predict_proba(x1_np)
                lat_ms[i] = (time.perf_counter() - t0) * 1000.0
        finally:
            if clf is not None and orig_jobs is not None and hasattr(clf, "set_params"):
                clf.set_params(n_jobs=orig_jobs)
    else:
        assert isinstance(model, nn.Module)
        model_cpu = copy.deepcopy(model).to(dtype=torch.float32, device="cpu").eval()
        x1_t = torch.from_numpy(x1_np)
        with torch.no_grad():
            for _ in range(int(n_warmup)):
                _ = model_cpu(x1_t)
            for i in range(int(n_iters)):
                t0 = time.perf_counter()
                _ = model_cpu(x1_t)
                lat_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "n_iters": int(n_iters),
        "median_ms": float(np.median(lat_ms)),
        "mean_ms": float(np.mean(lat_ms)),
        "p95_ms": float(np.percentile(lat_ms, 95.0)),
        "p99_ms": float(np.percentile(lat_ms, 99.0)),
    }


def benchmark_gpu_batch_throughput(
    model: Any,
    x_batch_256: torch.Tensor,
    device: torch.device,
    n_warmup: int = 50,
    n_iters: int = 500,
) -> dict[str, Any]:
    """Measure synchronized FP32 batch=256 throughput (GPU for neural, CPU for LightGBM)."""
    x_np = x_batch_256.detach().cpu().numpy().astype(np.float32)
    bs = int(x_np.shape[0])

    if isinstance(model, LightGBMAdvClassifier):
        for _ in range(min(10, int(n_warmup))):
            model.predict_proba(x_np)
        n_gbdt = min(100, int(n_iters))
        t0 = time.perf_counter()
        for _ in range(n_gbdt):
            model.predict_proba(x_np)
        elapsed = time.perf_counter() - t0
        batch_ms = (elapsed / float(n_gbdt)) * 1000.0
        return {
            "device": "cpu_tree_batch",
            "batch_size": bs,
            "batch_ms": float(batch_ms),
            "flows_per_sec": float((bs * n_gbdt) / max(elapsed, 1e-12)),
        }

    assert isinstance(model, nn.Module)
    if device.type != "cuda":
        return {"device": str(device), "batch_size": bs, "batch_ms": None, "flows_per_sec": None}

    mod_dev = model.to(device=device, dtype=torch.float32).eval()
    xb = x_batch_256.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(int(n_warmup)):
            _ = mod_dev(xb)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(int(n_iters)):
            _ = mod_dev(xb)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    return {
        "device": "cuda",
        "batch_size": bs,
        "batch_ms": float((elapsed / float(n_iters)) * 1000.0),
        "flows_per_sec": float((bs * int(n_iters)) / max(elapsed, 1e-12)),
    }


def benchmark_cpu_batch_throughput(
    model: Any,
    x_batch_256: torch.Tensor,
    n_threads: int = 8,
    n_warmup: int = 20,
    n_iters: int = 100,
) -> dict[str, Any]:
    """Measure identical-hardware CPU batch=256 throughput (flows/s) for both neural and GBDT models."""
    x_np = np.ascontiguousarray(x_batch_256.detach().cpu().numpy(), dtype=np.float32)
    bs = int(x_np.shape[0])
    safe_t = max(1, int(n_threads))

    if isinstance(model, LightGBMAdvClassifier):
        clf = model.model
        orig_jobs = getattr(clf, "n_jobs", None) if clf is not None else None
        try:
            if clf is not None and hasattr(clf, "set_params"):
                clf.set_params(n_jobs=safe_t)
            for _ in range(min(10, int(n_warmup))):
                model.predict_proba(x_np)
            t0 = time.perf_counter()
            for _ in range(int(n_iters)):
                model.predict_proba(x_np)
            elapsed = time.perf_counter() - t0
        finally:
            if clf is not None and orig_jobs is not None and hasattr(clf, "set_params"):
                clf.set_params(n_jobs=orig_jobs)
        return {
            "device": f"cpu_{safe_t}t",
            "batch_size": bs,
            "batch_ms": float((elapsed / float(n_iters)) * 1000.0),
            "flows_per_sec": float((bs * int(n_iters)) / max(elapsed, 1e-12)),
        }

    assert isinstance(model, nn.Module)
    prev_t = torch.get_num_threads()
    try:
        try:
            torch.set_num_threads(safe_t)
        except RuntimeError:
            pass
        mod_cpu = copy.deepcopy(model).to(dtype=torch.float32, device="cpu").eval()
        xb = torch.from_numpy(x_np)
        with torch.no_grad():
            for _ in range(int(n_warmup)):
                _ = mod_cpu(xb)
            t0 = time.perf_counter()
            for _ in range(int(n_iters)):
                _ = mod_cpu(xb)
            elapsed = time.perf_counter() - t0
    finally:
        try:
            torch.set_num_threads(prev_t)
        except RuntimeError:
            pass

    return {
        "device": f"cpu_{safe_t}t",
        "batch_size": bs,
        "batch_ms": float((elapsed / float(n_iters)) * 1000.0),
        "flows_per_sec": float((bs * int(n_iters)) / max(elapsed, 1e-12)),
    }
