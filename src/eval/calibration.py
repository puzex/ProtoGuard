"""Three-step low-FPR calibration protocol and exact/cluster confidence intervals."""

from __future__ import annotations

import numpy as np
from scipy import stats


def calibrate_threshold(
    benign_scores: np.ndarray,
    target_fpr: float,
) -> tuple[float, int, int]:
    """枚举唯一分数+哨兵上界，返回满足 FPR <= target_fpr 的最低阈值 tau、误报数与分母 N_b。"""
    scores = np.asarray(benign_scores, dtype=np.float64).reshape(-1)
    n_b = int(scores.shape[0])
    if n_b == 0:
        raise ValueError("benign_scores must be non-empty")
    if not np.isfinite(scores).all():
        raise ValueError("benign_scores contains non-finite values")
    if not (0.0 <= target_fpr <= 1.0):
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}")

    sorted_scores = np.sort(scores)
    unique_scores = np.unique(sorted_scores)
    max_score = float(unique_scores[-1])
    sentinel = max_score + max(1e-6, abs(max_score) * 1e-6)
    candidates = np.append(unique_scores, sentinel)

    # Alert triggers when score >= tau; side='left' returns index of first element >= tau.
    idx = np.searchsorted(sorted_scores, candidates, side="left")
    fp_counts = n_b - idx
    fprs = fp_counts / float(n_b)

    valid_mask = fprs <= target_fpr
    if not np.any(valid_mask):
        # Sentinel guarantees fp_counts == 0, so this is only defensive.
        chosen_idx = len(candidates) - 1
    else:
        chosen_idx = int(np.argmax(valid_mask))

    tau = float(candidates[chosen_idx])
    fp = int(fp_counts[chosen_idx])
    return tau, fp, n_b


def exact_binomial_ci(
    fp_count: int,
    n_benign: int,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Compute empirical FPR, exact one-sided upper bound, and Clopper-Pearson two-sided CI."""
    if n_benign <= 0:
        raise ValueError(f"n_benign must be positive, got {n_benign}")
    if not (0 <= fp_count <= n_benign):
        raise ValueError(f"fp_count={fp_count} invalid for n_benign={n_benign}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    alpha = 1.0 - confidence
    fpr = float(fp_count) / float(n_benign)

    if fp_count == 0:
        one_sided_upper = float(1.0 - alpha ** (1.0 / float(n_benign)))
        ci_low = 0.0
    else:
        one_sided_upper = float(stats.beta.ppf(confidence, fp_count + 1, n_benign - fp_count))
        ci_low = float(stats.beta.ppf(alpha / 2.0, fp_count, n_benign - fp_count + 1))

    if fp_count == n_benign:
        ci_high = 1.0
    else:
        ci_high = float(stats.beta.ppf(1.0 - alpha / 2.0, fp_count + 1, n_benign - fp_count))

    return {
        "fpr": fpr,
        "one_sided_upper": one_sided_upper,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "fp_count": float(fp_count),
        "n_benign": float(n_benign),
    }


def cluster_bootstrap_fpr_ci(
    benign_scores: np.ndarray,
    group_ids: np.ndarray,
    tau: float,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate session/cluster-level FPR uncertainty via cluster bootstrap."""
    scores = np.asarray(benign_scores, dtype=np.float64).reshape(-1)
    groups = np.asarray(group_ids).reshape(-1)
    if scores.shape[0] != groups.shape[0]:
        raise ValueError("benign_scores and group_ids must have matching length")
    if scores.shape[0] == 0:
        raise ValueError("benign_scores must be non-empty")

    fp_ind = (scores >= float(tau)).astype(np.float64)
    _, inverse = np.unique(groups, return_inverse=True)
    n_groups = int(inverse.max()) + 1

    group_fp = np.bincount(inverse, weights=fp_ind, minlength=n_groups).astype(np.float64)
    group_tot = np.bincount(inverse, minlength=n_groups).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))
    boot_fp = group_fp[idx].sum(axis=1)
    boot_tot = group_tot[idx].sum(axis=1)
    boot_fpr = boot_fp / np.maximum(boot_tot, 1.0)

    alpha = 1.0 - confidence
    ci_low, ci_high = np.quantile(boot_fpr, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "fpr": float(fp_ind.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_flows": float(scores.shape[0]),
        "n_groups": float(n_groups),
    }


def calibrate_threshold_for_target_dr(
    mal_scores: np.ndarray,
    target_dr: float,
) -> tuple[float, int, int]:
    """Select highest threshold tau achieving detection rate >= target_dr on malicious scores."""
    scores = np.asarray(mal_scores, dtype=np.float64).reshape(-1)
    n_mal = int(scores.shape[0])
    if n_mal == 0:
        raise ValueError("mal_scores must be non-empty")
    if not (0.0 <= target_dr <= 1.0):
        raise ValueError(f"target_dr must be in [0, 1], got {target_dr}")

    sorted_scores = np.sort(scores)
    unique_scores = np.unique(sorted_scores)
    min_score = float(unique_scores[0])
    lower_sentinel = min_score - max(1e-6, abs(min_score) * 1e-6)
    candidates = np.concatenate([[lower_sentinel], unique_scores])

    idx = np.searchsorted(sorted_scores, candidates, side="left")
    det_counts = n_mal - idx
    drs = det_counts / float(n_mal)

    valid_idx = np.where(drs >= target_dr)[0]
    chosen_idx = int(valid_idx[-1]) if valid_idx.size > 0 else 0
    return float(candidates[chosen_idx]), int(det_counts[chosen_idx]), n_mal
