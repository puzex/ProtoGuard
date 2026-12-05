"""Formal n=8 paired Wilcoxon + Holm-Bonferroni significance report (CIC-IDS2017)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.stats import holm_bonferroni_adjust, paired_wilcoxon_report

COMPARATORS = ["TRADES", "CPGD-AT", "CPGD-AT+EMA", "Feature-Masking"]
ORIG_COMPARATORS = ["TRADES", "CPGD-AT", "Feature-Masking"]
ALL_CORE = ["TRADES", "CPGD-AT", "CPGD-AT+EMA", "Feature-Masking", "ProtoGuard"]

SLUG_MAP = {
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "CPGD-AT+EMA": "cpgd_at_ema",
    "Feature-Masking": "feature_masking",
    "ProtoGuard": "protoguard",
}


def _extract_metrics(rec: dict[str, Any]) -> dict[str, float]:
    f001 = rec["fpr_0.1pct"]
    f010 = rec["fpr_1pct"]
    return {
        "clean_macro_f1": float(rec["clean_macro_f1"]),
        "fixed_dr95_test_fpr": float(rec["fixed_dr95_test_fpr"]["fpr"]),
        "fixed_dr99_test_fpr": float(rec["fixed_dr99_test_fpr"]["fpr"]),
        "test_fpr_0.1pct": float(f001["test_fpr_ci"]["fpr"]),
        "DR_clean_0.1pct": float(f001["DR_clean"]),
        "minority_alert_recall_0.1pct": float(f001["minority_alert_recall"]),
        "minority_fine_recall_0.1pct": float(f001["minority_fine_recall"]),
        "CPGD_ER_all_0.1pct": float(f001["cpgd_sub"]["ER_all"] if "cpgd_sub" in f001 else f001["cpgd_full"]["ER_all"]),
        "CPGD_ER_cond_0.1pct": float(f001["cpgd_sub"]["ER_conditional"] if "cpgd_sub" in f001 else f001["cpgd_full"]["ER_conditional"]),
        "CPGD_ER_micro_pop_0.1pct": float(f001["cpgd_sub"]["ER_all_micro_pop"] if "cpgd_sub" in f001 else f001["cpgd_full"]["ER_all_micro_pop"]),
        "CAA_ER_all_0.1pct": float(f001["caa"]["ER_all"]),
        "CAA_ER_cond_0.1pct": float(f001["caa"]["ER_conditional"]),
        "CAA_ER_cond_micro_pop_0.1pct": float(f001["caa"]["ER_conditional_micro_pop"]),
        "CAA_ER_micro_pop_0.1pct": float(f001["caa"]["ER_all_micro_pop"]),
        "CAA_ER_macro_pop_0.1pct": float(f001["caa"]["ER_all_macro_pop"]),
        "Union_ER_all_0.1pct": float(f001["union"]["ER_all"]),
        "Union_ER_cond_0.1pct": float(f001["union"]["ER_conditional"]),
        "Union_ER_cond_micro_pop_0.1pct": float(f001["union"]["ER_conditional_micro_pop"]),
        "Union_ER_micro_pop_0.1pct": float(f001["union"]["ER_all_micro_pop"]),
        "MoEvA2_ER_all_0.1pct": float(f001["moeva2_score_bb"]["ER_all"]),
        "MoEvA2_ER_cond_0.1pct": float(f001["moeva2_score_bb"]["ER_conditional"]),
        "DR_clean_1pct": float(f010["DR_clean"]),
        "CAA_ER_all_1pct": float(f010["caa"]["ER_all"]),
        "Union_ER_all_1pct": float(f010["union"]["ER_all"]),
        "MoEvA2_ER_all_1pct": float(f010["moeva2_score_bb"]["ER_all"]),
    }


def _agg_mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute formal n=8 paired Wilcoxon + Holm-Bonferroni stats.")
    parser.add_argument("--dataset", default="cic2017", choices=["cic2017", "unsw_nb15"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    parser.add_argument("--min-n", type=int, default=8)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    log_dir = PROJECT_ROOT / "results" / "logs" / f"main_{args.dataset}"
    seeds = [int(s) for s in args.seeds]
    if len(seeds) < args.min_n:
        raise ValueError(f"Expected >= {args.min_n} paired seeds, got {len(seeds)}: {seeds}")

    active_comparators = [c for c in COMPARATORS if all((log_dir / f"{SLUG_MAP[c]}_seed{s}.json").exists() for s in seeds)]
    active_all = active_comparators + ["ProtoGuard"]

    per_method_seed: dict[str, dict[int, dict[str, float]]] = {}
    for m in active_all:
        slug = SLUG_MAP[m]
        per_method_seed[m] = {}
        for s in seeds:
            p = log_dir / f"{slug}_seed{s}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing per-seed log: {p}")
            with p.open("r", encoding="utf-8") as handle:
                per_method_seed[m][s] = _extract_metrics(json.load(handle))

    metric_keys = list(next(iter(per_method_seed["ProtoGuard"].values())).keys())
    summary: dict[str, dict[str, Any]] = {}
    for m in active_all:
        summary[m] = {
            k: _agg_mean_std([per_method_seed[m][s][k] for s in seeds]) for k in metric_keys
        }

    # Per-metric Holm-Bonferroni correction across comparator pairs
    paired_per_metric: dict[str, dict[str, Any]] = {}
    for k in metric_keys:
        raw_reports = []
        p_vals = []
        for comp in active_comparators:
            base_vals = [per_method_seed[comp][s][k] for s in seeds]
            prop_vals = [per_method_seed["ProtoGuard"][s][k] for s in seeds]
            rep = paired_wilcoxon_report(base_vals, prop_vals, min_n_for_test=args.min_n)
            raw_reports.append((comp, rep))
            p_vals.append(rep["p_value"])
        adj_p = holm_bonferroni_adjust(p_vals)
        paired_per_metric[k] = {}
        for (comp, rep), p_holm in zip(raw_reports, adj_p):
            rep[f"p_value_holm_m{len(active_comparators)}"] = p_holm
            rep["p_value_holm_m3"] = p_holm
            rep["significant_0.05_holm_m3"] = bool(p_holm is not None and p_holm < 0.05)
            paired_per_metric[k][f"{comp}_vs_ProtoGuard"] = rep

    # Joint primary hypothesis family (m=6 for orig 3 comparators, m=2 post-hoc for CPGD-AT+EMA, plus pooled m=8)
    orig_pairs = [(mk, cp) for mk in ("CAA_ER_all_0.1pct", "DR_clean_0.1pct") for cp in ORIG_COMPARATORS if cp in active_comparators]
    orig_p_holm = holm_bonferroni_adjust([paired_per_metric[mk][f"{cp}_vs_ProtoGuard"]["p_value"] for mk, cp in orig_pairs])
    orig_holm_map = {pair: p_adj for pair, p_adj in zip(orig_pairs, orig_p_holm)}

    ema_pairs = [(mk, "CPGD-AT+EMA") for mk in ("CAA_ER_all_0.1pct", "DR_clean_0.1pct")] if "CPGD-AT+EMA" in active_comparators else []
    ema_p_holm = holm_bonferroni_adjust([paired_per_metric[mk][f"{cp}_vs_ProtoGuard"]["p_value"] for mk, cp in ema_pairs]) if ema_pairs else []
    ema_holm_map = {pair: p_adj for pair, p_adj in zip(ema_pairs, ema_p_holm)}

    primary_pairs: list[tuple[str, str]] = []
    primary_p: list[float | None] = []
    for metric_k in ("CAA_ER_all_0.1pct", "DR_clean_0.1pct"):
        for comp in active_comparators:
            primary_pairs.append((metric_k, comp))
            primary_p.append(paired_per_metric[metric_k][f"{comp}_vs_ProtoGuard"]["p_value"])
    primary_p_holm = holm_bonferroni_adjust(primary_p)
    joint_primary_family: list[dict[str, Any]] = []
    for (metric_k, comp), p_raw, p_adj in zip(primary_pairs, primary_p, primary_p_holm):
        rep = paired_per_metric[metric_k][f"{comp}_vs_ProtoGuard"]
        lower_better = "ER" in metric_k or "fpr" in metric_k
        diff_m = float(rep["diff_mean"])
        p_m6 = orig_holm_map.get((metric_k, comp))
        p_ema_m2 = ema_holm_map.get((metric_k, comp))
        sig_p = p_ema_m2 if comp == "CPGD-AT+EMA" else p_m6
        if sig_p is not None and float(sig_p) < 0.05:
            direction = (
                "ProtoGuard_better"
                if ((lower_better and diff_m < 0.0) or (not lower_better and diff_m > 0.0))
                else "Comparator_better"
            )
        else:
            direction = "No_sig_diff"
        entry_j: dict[str, Any] = {
            "metric": metric_k,
            "comparator": comp,
            "base_mean": rep["base_mean"],
            "prop_mean": rep["prop_mean"],
            "diff_mean": diff_m,
            "paired_diffs": rep["paired_diffs"],
            "ci95_diff": [rep["diff_ci95_low"], rep["diff_ci95_high"]],
            "p_value_raw": p_raw,
            "p_value_holm_m6": p_m6,
            "p_value_holm_all": p_adj,
            "m_family": len(primary_pairs),
            "significant_0.05_holm_m6": bool(p_m6 is not None and float(p_m6) < 0.05),
            "significant_0.05_holm_all": bool(p_adj is not None and p_adj < 0.05),
            "direction": direction,
        }
        if comp == "CPGD-AT+EMA":
            entry_j["p_value_holm_ema_m2"] = p_ema_m2
            entry_j["posthoc_ema_m2"] = True
            entry_j["significant_0.05_holm_ema_m2"] = bool(p_ema_m2 is not None and float(p_ema_m2) < 0.05)
        if comp in ("CPGD-AT", "CPGD-AT+EMA") and metric_k == "CAA_ER_all_0.1pct":
            ni_margin = 0.02
            entry_j["non_inferiority_margin_delta_ni"] = ni_margin
            entry_j["non_inferior_95ci"] = bool(rep["diff_ci95_high"] <= ni_margin)
        joint_primary_family.append(entry_j)

    secondary_exploratory_keys = [
        "clean_macro_f1",
        "minority_alert_recall_0.1pct",
        "minority_fine_recall_0.1pct",
        "CAA_ER_cond_micro_pop_0.1pct",
        "CAA_ER_macro_pop_0.1pct",
        "Union_ER_cond_0.1pct",
        "Union_ER_cond_micro_pop_0.1pct",
    ]
    secondary_exploratory = {
        k: [
            {
                "comparator": comp,
                "base_mean": paired_per_metric[k][f"{comp}_vs_ProtoGuard"]["base_mean"],
                "prop_mean": paired_per_metric[k][f"{comp}_vs_ProtoGuard"]["prop_mean"],
                "diff_mean": paired_per_metric[k][f"{comp}_vs_ProtoGuard"]["diff_mean"],
                "p_value_raw": paired_per_metric[k][f"{comp}_vs_ProtoGuard"]["p_value"],
                "p_value_holm_m3": paired_per_metric[k][f"{comp}_vs_ProtoGuard"]["p_value_holm_m3"],
                "significant_0.05_holm_m3": paired_per_metric[k][f"{comp}_vs_ProtoGuard"]["significant_0.05_holm_m3"],
            }
            for comp in active_comparators
        ]
        for k in secondary_exploratory_keys
        if k in paired_per_metric
    }

    # Integrity check that main Table 4 summary still holds n=5 seeds [42..46]
    main_summary_path = PROJECT_ROOT / "results" / "logs" / f"main_{args.dataset}_summary.json"
    main_table4_seeds: list[int] | None = None
    if main_summary_path.exists():
        with main_summary_path.open("r", encoding="utf-8") as handle:
            main_table4_seeds = json.load(handle).get("seeds")

    out_payload = {
        "dataset": args.dataset,
        "seeds": seeds,
        "n_paired": len(seeds),
        "min_n_for_test": int(args.min_n),
        "main_table4_summary_seeds": main_table4_seeds,
        "methods_summary": summary,
        "paired_vs_protoguard_holm_m3": paired_per_metric,
        "joint_primary_family_holm_m6": joint_primary_family,
        "secondary_exploratory_family_holm_m3": secondary_exploratory,
    }

    out_path = (
        Path(args.out)
        if args.out is not None
        else PROJECT_ROOT / "results" / "logs" / f"significance_n8_{args.dataset}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(out_payload, handle, indent=2)
    print(f"Saved n={len(seeds)} formal significance report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
