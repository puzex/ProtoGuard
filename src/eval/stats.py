"""Paired statistical reporting, exact two-sided Wilcoxon (n>=8), and Holm correction."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import t as student_t, wilcoxon


def paired_wilcoxon_report(
    base_scores: Sequence[float],
    prop_scores: Sequence[float],
    min_n_for_test: int = 8,
) -> dict[str, Any]:
    """
    Report paired descriptive statistics and enforce n >= min_n_for_test before
    running exact two-sided Wilcoxon signed-rank tests (prohibiting p < 0.05 on n=5).
    """
    base = np.asarray(base_scores, dtype=np.float64).reshape(-1)
    prop = np.asarray(prop_scores, dtype=np.float64).reshape(-1)
    if base.shape != prop.shape:
        raise ValueError(f"Shape mismatch: base {base.shape} vs prop {prop.shape}")
    if base.shape[0] == 0:
        raise ValueError("Paired score sequences must be non-empty")

    n = int(base.shape[0])
    diffs = prop - base
    ddof = 1 if n > 1 else 0

    diff_mean = float(np.mean(diffs))
    diff_std = float(np.std(diffs, ddof=ddof))
    if n > 1 and diff_std > 0.0:
        half_w = float(student_t.ppf(0.975, df=n - 1) * diff_std / np.sqrt(n))
    else:
        half_w = 0.0

    report: dict[str, Any] = {
        "n": n,
        "base_mean": float(np.mean(base)),
        "base_std": float(np.std(base, ddof=ddof)),
        "prop_mean": float(np.mean(prop)),
        "prop_std": float(np.std(prop, ddof=ddof)),
        "diff_mean": diff_mean,
        "diff_std": diff_std,
        "diff_ci95_low": float(diff_mean - half_w),
        "diff_ci95_high": float(diff_mean + half_w),
        "paired_diffs": [float(v) for v in diffs],
    }

    if n < min_n_for_test:
        report["wilcoxon_tested"] = False
        report["statistic"] = None
        report["p_value"] = None
        report["note"] = f"descriptive_only_n_lt_{min_n_for_test}"
        return report

    if np.allclose(diffs, 0.0):
        report["wilcoxon_tested"] = True
        report["statistic"] = 0.0
        report["p_value"] = 1.0
        report["note"] = "all_zero_differences"
        return report

    res = wilcoxon(diffs, alternative="two-sided", method="exact")
    report["wilcoxon_tested"] = True
    report["statistic"] = float(res.statistic)
    report["p_value"] = float(res.pvalue)
    report["note"] = "exact_two_sided_wilcoxon"
    return report


def holm_bonferroni_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Apply Holm-Bonferroni step-down adjustment preserving None positions."""
    indexed = [(i, float(p)) for i, p in enumerate(p_values) if p is not None]
    adjusted: list[float | None] = [None] * len(p_values)
    if not indexed:
        return adjusted

    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = float(m - rank)
        adj = min(1.0, max(running_max, p_val * factor))
        running_max = adj
        adjusted[orig_idx] = adj
    return adjusted
