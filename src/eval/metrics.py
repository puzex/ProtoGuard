"""Evaluation metrics: clean DR, conditional/all ER, minority recall, union, coarse sums."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_evasion_metrics(
    y_true: np.ndarray,
    scores_clean: np.ndarray,
    scores_adv: np.ndarray,
    tau: float,
    benign_idx: int,
    class_weights_pop: dict[int, int] | None = None,
) -> dict[str, float]:
    """统一返回 DR_clean = D/N, ER_conditional = H/D, ER_all = (N-D+H)/N 及分层加权还原值。"""
    y_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    sc_clean = np.asarray(scores_clean, dtype=np.float64).reshape(-1)
    sc_adv = np.asarray(scores_adv, dtype=np.float64).reshape(-1)
    if not (y_arr.shape == sc_clean.shape == sc_adv.shape):
        raise ValueError("y_true, scores_clean, and scores_adv must share shape (N,)")

    mal_mask = y_arr != benign_idx
    n_mal = int(mal_mask.sum())
    if n_mal == 0:
        raise ValueError("No malicious samples found in y_true")

    y_mal = y_arr[mal_mask]
    det_clean = sc_clean[mal_mask] >= float(tau)
    evaded_cond = det_clean & (sc_adv[mal_mask] < float(tau))

    d_cnt = int(det_clean.sum())
    h_cnt = int(evaded_cond.sum())

    dr_clean = float(d_cnt) / float(n_mal)
    er_cond = float(h_cnt) / float(d_cnt) if d_cnt > 0 else float("nan")
    er_all = float(n_mal - d_cnt + h_cnt) / float(n_mal)

    result: dict[str, float] = {
        "N": float(n_mal),
        "D": float(d_cnt),
        "N_minus_D": float(n_mal - d_cnt),
        "H": float(h_cnt),
        "DR_clean": dr_clean,
        "ER_conditional": er_cond,
        "ER_all": er_all,
    }

    if class_weights_pop is not None:
        unique_mal_classes = np.unique(y_mal)
        total_pop_n = 0.0
        weighted_d_pop = 0.0
        weighted_h_pop = 0.0
        weighted_er_all_pop = 0.0
        macro_er_all_vals: list[float] = []
        macro_er_cond_vals: list[float] = []

        for cls_id in unique_mal_classes:
            cls_int = int(cls_id)
            if cls_int not in class_weights_pop:
                raise KeyError(f"Missing population count for malicious class {cls_int}")
            pop_n_c = float(class_weights_pop[cls_int])
            if pop_n_c <= 0.0:
                continue

            cls_mask = y_mal == cls_int
            n_c = float(cls_mask.sum())
            d_c = float(det_clean[cls_mask].sum())
            h_c = float(evaded_cond[cls_mask].sum())

            dr_c = d_c / n_c
            er_all_c = (n_c - d_c + h_c) / n_c

            total_pop_n += pop_n_c
            weighted_d_pop += pop_n_c * dr_c
            weighted_h_pop += pop_n_c * (h_c / n_c)
            weighted_er_all_pop += pop_n_c * er_all_c
            macro_er_all_vals.append(er_all_c)
            if d_c > 0.0:
                macro_er_cond_vals.append(h_c / d_c)

        result["DR_clean_micro_pop"] = (
            weighted_d_pop / total_pop_n if total_pop_n > 0.0 else float("nan")
        )
        result["ER_all_micro_pop"] = (
            weighted_er_all_pop / total_pop_n if total_pop_n > 0.0 else float("nan")
        )
        result["ER_all_macro_pop"] = (
            float(np.mean(macro_er_all_vals)) if macro_er_all_vals else float("nan")
        )
        result["ER_conditional_micro_pop"] = (
            weighted_h_pop / weighted_d_pop if weighted_d_pop > 0.0 else float("nan")
        )
        result["ER_conditional_macro_pop"] = (
            float(np.mean(macro_er_cond_vals)) if macro_er_cond_vals else float("nan")
        )

    return result


def compute_minority_recall(
    y_true: np.ndarray,
    probs: np.ndarray,
    tau: float,
    benign_idx: int,
    minority_classes: Sequence[int],
) -> dict[str, float]:
    """Compute per-class and macro alert recall (S_mal >= tau) and fine-class recall."""
    y_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    prob_arr = np.asarray(probs, dtype=np.float64)
    if prob_arr.ndim != 2 or prob_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("probs must have shape (N, C) matching y_true")

    scores_mal = 1.0 - prob_arr[:, benign_idx]
    alert_mask = scores_mal >= float(tau)

    mal_probs = prob_arr.copy()
    mal_probs[:, benign_idx] = -1.0
    fine_preds = np.argmax(mal_probs, axis=1)

    out: dict[str, float] = {}
    alert_recalls: list[float] = []
    fine_recalls: list[float] = []

    for cls_id in minority_classes:
        cls_int = int(cls_id)
        cls_mask = y_arr == cls_int
        if not cls_mask.any():
            out[f"class_{cls_int}_alert_recall"] = float("nan")
            out[f"class_{cls_int}_fine_recall"] = float("nan")
            continue
        alert_rec = float(alert_mask[cls_mask].mean())
        fine_rec = float((alert_mask[cls_mask] & (fine_preds[cls_mask] == cls_int)).mean())
        out[f"class_{cls_int}_alert_recall"] = alert_rec
        out[f"class_{cls_int}_fine_recall"] = fine_rec
        alert_recalls.append(alert_rec)
        fine_recalls.append(fine_rec)

    out["minority_alert_recall"] = float(np.mean(alert_recalls)) if alert_recalls else float("nan")
    out["minority_fine_recall"] = float(np.mean(fine_recalls)) if fine_recalls else float("nan")
    return out


def compute_union_evasion(
    y_true: np.ndarray,
    scores_clean: np.ndarray,
    attack_scores: dict[str, np.ndarray],
    tau: float,
    benign_idx: int,
    class_weights_pop: dict[int, int] | None = None,
) -> dict[str, float]:
    """Merge successful evasion per sample ID across multiple attacks via min score."""
    if not attack_scores:
        raise ValueError("attack_scores must be non-empty")
    score_arrays = [np.asarray(v, dtype=np.float64).reshape(-1) for v in attack_scores.values()]
    stacked = np.stack(score_arrays, axis=0)
    min_scores = np.min(stacked, axis=0)
    union_res = compute_evasion_metrics(
        y_true=y_true,
        scores_clean=scores_clean,
        scores_adv=min_scores,
        tau=tau,
        benign_idx=benign_idx,
        class_weights_pop=class_weights_pop,
    )
    # Hard union axiom assertion on the matched sample set
    for atk_name, arr in attack_scores.items():
        single = compute_evasion_metrics(
            y_true=y_true,
            scores_clean=scores_clean,
            scores_adv=np.asarray(arr, dtype=np.float64).reshape(-1),
            tau=tau,
            benign_idx=benign_idx,
            class_weights_pop=class_weights_pop,
        )
        if union_res["ER_all"] + 1e-12 < single["ER_all"]:
            raise AssertionError(
                f"Union axiom violated on ER_all vs {atk_name}: "
                f"{union_res['ER_all']:.6f} < {single['ER_all']:.6f}"
            )
        if (
            np.isfinite(union_res["ER_conditional"])
            and np.isfinite(single["ER_conditional"])
            and union_res["ER_conditional"] + 1e-12 < single["ER_conditional"]
        ):
            raise AssertionError(
                f"Union axiom violated on ER_conditional vs {atk_name}: "
                f"{union_res['ER_conditional']:.6f} < {single['ER_conditional']:.6f}"
            )
    return union_res


def compute_coarse_probs(
    probs: np.ndarray,
    fine_to_coarse: dict[int, int],
    num_coarse: int,
) -> np.ndarray:
    """Aggregate fine-class probabilities by summing P(G|x) = sum_{c in G} p_c(x)."""
    prob_arr = np.asarray(probs, dtype=np.float64)
    if prob_arr.ndim != 2:
        raise ValueError(f"Expected 2-D probs array, got shape {prob_arr.shape}")
    if num_coarse <= 0:
        raise ValueError(f"num_coarse must be positive, got {num_coarse}")

    coarse = np.zeros((prob_arr.shape[0], num_coarse), dtype=np.float64)
    for fine_idx, coarse_idx in fine_to_coarse.items():
        if not (0 <= fine_idx < prob_arr.shape[1]):
            raise ValueError(f"fine_idx={fine_idx} out of range")
        if not (0 <= coarse_idx < num_coarse):
            raise ValueError(f"coarse_idx={coarse_idx} out of range")
        coarse[:, coarse_idx] += prob_arr[:, fine_idx]
    return coarse
