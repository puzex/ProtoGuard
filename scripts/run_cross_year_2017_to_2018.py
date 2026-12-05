"""Cross-year temporal drift evaluation: CIC-IDS2017 models -> CSE-CIC-IDS2018 (RQ6 Table 7)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import (
    ALL_METHODS,
    _build_neural_architecture,
    _predict_probs_batched,
)
from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_caa_attack, run_moeva2_attack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import calibrate_threshold, cluster_bootstrap_fpr_ci, exact_binomial_ci
from src.eval.metrics import (
    compute_coarse_probs,
    compute_evasion_metrics,
    compute_union_evasion,
)
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime

SLUG_MAP = {
    "Undefended": "undefended",
    "DAE": "dae",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "CPGD-AT+EMA": "cpgd_at_ema",
    "CFA": "cfa",
    "Feature-Masking": "feature_masking",
    "LightGBM-Adv": "lightgbm_adv",
    "ProtoGuard": "protoguard",
}

CAA_KEY_METHODS = {"Undefended", "TRADES", "CPGD-AT", "CPGD-AT+EMA", "Feature-Masking", "ProtoGuard"}
CAA_SEEDS = {42, 43, 44}


def _mean_std(vals: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "std": None}
    arr = np.asarray(clean, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": float(arr.std(ddof=ddof))}


def _load_model_for_method(
    method_name: str,
    seed: int,
    norm: FixedAffineNorm,
    spec: Any,
    num_classes_2017: int,
    train_cfg: dict[str, Any],
    device: torch.device,
) -> Any:
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
    slug = SLUG_MAP[method_name]
    if method_name == "LightGBM-Adv":
        return LightGBMAdvClassifier.load(ckpt_dir / f"{slug}_seed{seed}.joblib")
    model = _build_neural_architecture(method_name, norm, spec, num_classes_2017, train_cfg)
    state = torch.load(ckpt_dir / f"{slug}_seed{seed}.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def _eval_operating_point(
    op_name: str,
    tau: float,
    test_scores: np.ndarray,
    test_b_mask: np.ndarray,
    test_groups: np.ndarray,
    y_fine_test: np.ndarray,
    y_coarse_test: np.ndarray,
    coarse_names: list[str],
    class_weights_pop_2018: dict[int, int],
    strat_clean_scores: np.ndarray,
    y_fine_strat: np.ndarray,
    strat_pop_weights: dict[int, int],
    cpgd_scores: np.ndarray | None,
    cpgd_sub_scores: np.ndarray | None,
    caa_clean_scores: np.ndarray,
    y_fine_caa: np.ndarray,
    caa_pop_weights: dict[int, int],
    caa_scores: np.ndarray | None,
    moeva_scores: np.ndarray | None,
    benign_idx: int,
    seed: int,
) -> dict[str, Any]:
    test_b_scores = test_scores[test_b_mask]
    n_b_test = int(test_b_mask.sum())
    fpr_ci = exact_binomial_ci(int((test_b_scores >= tau).sum()), n_b_test, confidence=0.95)
    cluster_ci = cluster_bootstrap_fpr_ci(
        test_b_scores, test_groups[test_b_mask], tau=tau, n_boot=1000, seed=seed
    )

    clean_m = compute_evasion_metrics(
        y_fine_test,
        test_scores,
        test_scores,
        tau=tau,
        benign_idx=benign_idx,
        class_weights_pop=class_weights_pop_2018,
    )
    per_coarse_alert_dr: dict[str, float] = {}
    for cid in range(1, 7):
        mask = y_coarse_test == cid
        if mask.any():
            per_coarse_alert_dr[coarse_names[cid]] = float((test_scores[mask] >= tau).mean())
    fine_mal_drs = [
        float((test_scores[y_fine_test == cid] >= tau).mean())
        for cid in class_weights_pop_2018
        if (y_fine_test == cid).any()
    ]
    dr_clean_macro_pop = float(np.mean(fine_mal_drs)) if fine_mal_drs else float("nan")

    cpgd_m = (
        compute_evasion_metrics(
            y_fine_strat,
            strat_clean_scores,
            cpgd_scores,
            tau=tau,
            benign_idx=benign_idx,
            class_weights_pop=strat_pop_weights,
        )
        if cpgd_scores is not None
        else None
    )
    caa_m = (
        compute_evasion_metrics(
            y_fine_caa,
            caa_clean_scores,
            caa_scores,
            tau=tau,
            benign_idx=benign_idx,
            class_weights_pop=caa_pop_weights,
        )
        if caa_scores is not None
        else None
    )
    union_m = (
        compute_union_evasion(
            y_fine_caa,
            caa_clean_scores,
            {"caa": caa_scores, "cpgd": cpgd_sub_scores},
            tau=tau,
            benign_idx=benign_idx,
            class_weights_pop=caa_pop_weights,
        )
        if (caa_scores is not None and cpgd_sub_scores is not None)
        else None
    )
    moeva_m = (
        compute_evasion_metrics(
            y_fine_caa,
            caa_clean_scores,
            moeva_scores,
            tau=tau,
            benign_idx=benign_idx,
            class_weights_pop=caa_pop_weights,
        )
        if moeva_scores is not None
        else None
    )

    return {
        "operating_point": op_name,
        "tau": float(tau),
        "test_fpr_ci": fpr_ci,
        "test_cluster_fpr_ci": cluster_ci,
        "DR_clean": float(clean_m["DR_clean"]),
        "DR_clean_micro_pop": float(clean_m["DR_clean_micro_pop"]),
        "DR_clean_macro_pop": dr_clean_macro_pop,
        "per_coarse_alert_dr": per_coarse_alert_dr,
        "cpgd_full": cpgd_m,
        "caa": caa_m,
        "union": union_m,
        "moeva2_score_bb": moeva_m,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 2017 models on CSE-CIC-IDS2018 cross-year drift.")
    parser.add_argument("--config2017", default=str(PROJECT_ROOT / "configs" / "cic2017.yaml"))
    parser.add_argument("--parquet2018", default=str(PROJECT_ROOT / "data" / "processed_parquet" / "cic2018_eval.parquet"))
    parser.add_argument("--splits2018", default=str(PROJECT_ROOT / "data" / "splits" / "cic2018_eval"))
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--caa-n-jobs", type=int, default=6)
    parser.add_argument("--moeva-n-jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results" / "logs" / "cross_year_2017_to_2018.json"))
    args = parser.parse_args()

    with Path(args.config2017).open("r", encoding="utf-8") as handle:
        cfg17 = yaml.safe_load(handle)

    rt_cfg = cfg17.get("runtime", {})
    device = configure_runtime(max_threads=int(rt_cfg.get("max_threads", 8)))
    spec = load_fd_dag(PROJECT_ROOT / cfg17["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)

    # Reconstruct exact frozen CIC-IDS2017 training affine norm
    pq17 = PROJECT_ROOT / cfg17["dataset"]["parquet_path"]
    splits17_dir = PROJECT_ROOT / cfg17["dataset"]["splits_dir"]
    with (splits17_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
        meta17 = json.load(handle)
    splits17 = np.load(splits17_dir / "splits.npz")
    train_ds17 = ParquetFlowDataset(pq17, spec.feature_names, indices=splits17["train_idx"])
    norm = FixedAffineNorm.from_data(train_ds17.x, mode=str(cfg17["model"].get("norm_mode", "standard")))
    x_ref_np = train_ds17.x[: min(2048, len(train_ds17))].numpy()
    del train_ds17

    benign_idx = int(meta17["benign_label_id"])
    num_classes_2017 = int(meta17["num_classes"])
    eval_bs = int(rt_cfg.get("eval_batch_size", 4096))
    train_cfg = {**cfg17.get("model", {}), **cfg17.get("training", {})}
    step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    # Load CIC-IDS2018 eval Parquet + splits
    splits18_dir = Path(args.splits2018)
    with (splits18_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
        meta18 = json.load(handle)
    splits18 = np.load(splits18_dir / "splits.npz")

    table18 = pq.read_table(args.parquet2018)
    x18_np = np.column_stack([table18[col].to_numpy(zero_copy_only=False) for col in spec.feature_names]).astype(np.float32)
    x18_t = torch.from_numpy(x18_np)
    y_fine_18 = table18["fine_label_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    y_coarse_18 = table18["coarse_label_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    g18 = table18["group_id"].to_numpy(zero_copy_only=False).astype(np.int64)

    cal_b_idx = splits18["cal_benign_idx"]
    test_idx = splits18["test_idx"]
    strat_idx = splits18["stratified_mal_idx"]
    caa_idx = splits18["caa_sub_idx"]

    cal_x_benign_18 = x18_t[cal_b_idx]
    test_x_18 = x18_t[test_idx]
    y_fine_test = y_fine_18[test_idx]
    y_coarse_test = y_coarse_18[test_idx]
    g_test = g18[test_idx]
    test_b_mask = y_fine_test == benign_idx

    strat_x_18 = x18_t[strat_idx]
    y_fine_strat = y_fine_18[strat_idx]
    caa_x_18 = x18_t[caa_idx]
    y_fine_caa = y_fine_18[caa_idx]
    caa_in_strat_pos = np.searchsorted(strat_idx, caa_idx)
    assert np.array_equal(strat_idx[caa_in_strat_pos], caa_idx)

    fine_to_coarse_2017 = {int(k): int(v) for k, v in meta18["fine_to_coarse_2017"].items()}
    coarse_names: list[str] = list(meta18["coarse_names"])
    class_weights_pop_2018 = {
        int(k): int(v) for k, v in meta18["fine_pop_counts_raw"].items() if int(k) != 0
    }
    strat_pop_weights = {int(c): class_weights_pop_2018[int(c)] for c in np.unique(y_fine_strat)}
    caa_pop_weights = {int(c): class_weights_pop_2018[int(c)] for c in np.unique(y_fine_caa)}

    out_log_dir = PROJECT_ROOT / "results" / "logs" / "cross_year_2017_to_2018"
    out_log_dir.mkdir(parents=True, exist_ok=True)
    main17_log_dir = PROJECT_ROOT / "results" / "logs" / "main_cic2017"

    seeds = [int(s) for s in args.seeds]
    all_records: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in args.methods}

    for seed in seeds:
        for method in args.methods:
            slug = SLUG_MAP[method]
            per_seed_path = out_log_dir / f"{slug}_seed{seed}.json"
            if args.resume and per_seed_path.exists():
                with per_seed_path.open("r", encoding="utf-8") as handle:
                    all_records[method][seed] = json.load(handle)
                print(f"[2018 RESUME] Loaded {per_seed_path}", flush=True)
                continue

            t0 = time.perf_counter()
            model = _load_model_for_method(method, seed, norm, spec, num_classes_2017, train_cfg, device)
            is_tree = method == "LightGBM-Adv"

            with (main17_log_dir / f"{slug}_seed{seed}.json").open("r", encoding="utf-8") as handle:
                rec17 = json.load(handle)
            tau_2017 = float(rec17["tau_0.1pct"])

            cal_scores_18 = 1.0 - _predict_probs_batched(model, cal_x_benign_18, device, eval_bs)[:, benign_idx]
            tau_2018, cal_fp_2018, n_b_cal_2018 = calibrate_threshold(cal_scores_18, target_fpr=0.001)

            test_probs_16 = _predict_probs_batched(model, test_x_18, device, eval_bs)
            test_scores = 1.0 - test_probs_16[:, benign_idx]
            coarse_probs = compute_coarse_probs(test_probs_16, fine_to_coarse_2017, num_coarse=8)
            coarse_preds = np.argmax(coarse_probs, axis=1)
            coarse_f1_shared7 = float(
                f1_score(y_coarse_test, coarse_preds, labels=[0, 1, 2, 3, 4, 5, 6], average="macro", zero_division=0)
            )
            per_coarse_rec = {}
            for cid in range(7):
                cmask = y_coarse_test == cid
                per_coarse_rec[coarse_names[cid]] = float((coarse_preds[cmask] == cid).mean()) if cmask.any() else None

            strat_clean_scores = 1.0 - _predict_probs_batched(model, strat_x_18, device, eval_bs)[:, benign_idx]
            caa_clean_scores = strat_clean_scores[caa_in_strat_pos]

            if not is_tree:
                cpgd = DirectionAwareCPGD(
                    model=model,
                    repair_op=repair_op,
                    benign_idx=benign_idx,
                    steps=20,
                    step_size=step_size_vec,
                    n_restarts=1,
                    objective="margin",
                    use_feasible_scale=True,
                    projected_grad=False,
                    seed=seed,
                )
                cpgd_adv = cpgd.attack(strat_x_18.to(device)).cpu()
                cpgd_scores = 1.0 - _predict_probs_batched(model, cpgd_adv, device, eval_bs)[:, benign_idx]
                cpgd_sub_scores = cpgd_scores[caa_in_strat_pos]
            else:
                cpgd_scores = None
                cpgd_sub_scores = None

            caa_scores_17 = caa_scores_18 = None
            if (method in CAA_KEY_METHODS) and (seed in CAA_SEEDS):
                x_caa_17, _ = run_caa_attack(
                    model=model,
                    x_mal_phys=caa_x_18,
                    repair_op=cpu_rep,
                    spec=spec,
                    benign_idx=benign_idx,
                    tau=tau_2017,
                    x_ref=x_ref_np,
                    eps=0.5,
                    norm="Linf",
                    steps=10,
                    n_gen=10,
                    n_offsprings=20,
                    n_jobs=args.caa_n_jobs,
                    seed=seed,
                )
                caa_scores_17 = 1.0 - _predict_probs_batched(model, torch.from_numpy(x_caa_17), device, eval_bs)[:, benign_idx]
                if abs(tau_2018 - tau_2017) > 1e-6:
                    x_caa_18, _ = run_caa_attack(
                        model=model,
                        x_mal_phys=caa_x_18,
                        repair_op=cpu_rep,
                        spec=spec,
                        benign_idx=benign_idx,
                        tau=tau_2018,
                        x_ref=x_ref_np,
                        eps=0.5,
                        norm="Linf",
                        steps=10,
                        n_gen=10,
                        n_offsprings=20,
                        n_jobs=args.caa_n_jobs,
                        seed=seed,
                    )
                    caa_scores_18 = 1.0 - _predict_probs_batched(model, torch.from_numpy(x_caa_18), device, eval_bs)[:, benign_idx]
                else:
                    caa_scores_18 = caa_scores_17

            moeva_scores_17 = moeva_scores_18 = None
            if (method in ("LightGBM-Adv", "ProtoGuard")) and (seed in CAA_SEEDS):
                x_mov_17, _ = run_moeva2_attack(
                    model=model,
                    x_mal_phys=caa_x_18,
                    repair_op=cpu_rep,
                    spec=spec,
                    benign_idx=benign_idx,
                    tau=tau_2017,
                    x_ref=x_ref_np,
                    norm="Linf",
                    n_gen=10,
                    n_pop=20,
                    n_offsprings=20,
                    n_jobs=args.moeva_n_jobs,
                    seed=seed,
                )
                moeva_scores_17 = 1.0 - _predict_probs_batched(model, torch.from_numpy(x_mov_17), device, eval_bs)[:, benign_idx]
                if abs(tau_2018 - tau_2017) > 1e-6:
                    x_mov_18, _ = run_moeva2_attack(
                        model=model,
                        x_mal_phys=caa_x_18,
                        repair_op=cpu_rep,
                        spec=spec,
                        benign_idx=benign_idx,
                        tau=tau_2018,
                        x_ref=x_ref_np,
                        norm="Linf",
                        n_gen=10,
                        n_pop=20,
                        n_offsprings=20,
                        n_jobs=args.moeva_n_jobs,
                        seed=seed,
                    )
                    moeva_scores_18 = 1.0 - _predict_probs_batched(model, torch.from_numpy(x_mov_18), device, eval_bs)[:, benign_idx]
                else:
                    moeva_scores_18 = moeva_scores_17

            op_frozen_17 = _eval_operating_point(
                "frozen_tau_2017_0.1pct",
                tau_2017,
                test_scores,
                test_b_mask,
                g_test,
                y_fine_test,
                y_coarse_test,
                coarse_names,
                class_weights_pop_2018,
                strat_clean_scores,
                y_fine_strat,
                strat_pop_weights,
                cpgd_scores,
                cpgd_sub_scores,
                caa_clean_scores,
                y_fine_caa,
                caa_pop_weights,
                caa_scores_17,
                moeva_scores_17,
                benign_idx,
                seed,
            )
            op_recal_18 = _eval_operating_point(
                "recalibrated_tau_2018_0.1pct",
                tau_2018,
                test_scores,
                test_b_mask,
                g_test,
                y_fine_test,
                y_coarse_test,
                coarse_names,
                class_weights_pop_2018,
                strat_clean_scores,
                y_fine_strat,
                strat_pop_weights,
                cpgd_scores,
                cpgd_sub_scores,
                caa_clean_scores,
                y_fine_caa,
                caa_pop_weights,
                caa_scores_18,
                moeva_scores_18,
                benign_idx,
                seed,
            )

            rec = {
                "method": method,
                "seed": int(seed),
                "eval_seconds": float(time.perf_counter() - t0),
                "coarse_macro_f1_shared7": coarse_f1_shared7,
                "per_coarse_class_recall": per_coarse_rec,
                "n_b_cal_2018": int(n_b_cal_2018),
                "cal_fp_2018": int(cal_fp_2018),
                "frozen_2017_op": op_frozen_17,
                "recal_2018_op": op_recal_18,
            }
            with per_seed_path.open("w", encoding="utf-8") as handle:
                json.dump(rec, handle, indent=2)
            all_records[method][seed] = rec
            print(
                f"[2017->2018 {method} seed={seed}] cF1={coarse_f1_shared7:.4f} | "
                f"Frozen17(FPR={op_frozen_17['test_fpr_ci']['fpr']:.4f}, DR_mic={op_frozen_17['DR_clean_micro_pop']:.4f}) | "
                f"Recal18(FPR={op_recal_18['test_fpr_ci']['fpr']:.4f}, DR_mic={op_recal_18['DR_clean_micro_pop']:.4f})",
                flush=True,
            )

    summary_methods: dict[str, Any] = {}
    for m in args.methods:
        recs = [all_records[m][s] for s in seeds if s in all_records.get(m, {})]
        if not recs:
            continue

        def _agg_op(op_key: str) -> dict[str, Any]:
            return {
                "test_fpr": _mean_std([r[op_key]["test_fpr_ci"]["fpr"] for r in recs]),
                "DR_clean": _mean_std([r[op_key]["DR_clean"] for r in recs]),
                "DR_clean_micro_pop": _mean_std([r[op_key]["DR_clean_micro_pop"] for r in recs]),
                "DR_clean_macro_pop": _mean_std([r[op_key]["DR_clean_macro_pop"] for r in recs]),
                "cpgd_ER_all": _mean_std(
                    [r[op_key]["cpgd_full"]["ER_all"] for r in recs if r[op_key]["cpgd_full"] is not None]
                ),
                "cpgd_ER_micro_pop": _mean_std(
                    [r[op_key]["cpgd_full"]["ER_all_micro_pop"] for r in recs if r[op_key]["cpgd_full"] is not None]
                ),
                "caa_ER_all": _mean_std(
                    [r[op_key]["caa"]["ER_all"] for r in recs if r[op_key]["caa"] is not None]
                ),
                "caa_ER_micro_pop": _mean_std(
                    [r[op_key]["caa"]["ER_all_micro_pop"] for r in recs if r[op_key]["caa"] is not None]
                ),
                "union_ER_all": _mean_std(
                    [r[op_key]["union"]["ER_all"] for r in recs if r[op_key]["union"] is not None]
                ),
                "moeva2_ER_all": _mean_std(
                    [r[op_key]["moeva2_score_bb"]["ER_all"] for r in recs if r[op_key]["moeva2_score_bb"] is not None]
                ),
            }

        summary_methods[m] = {
            "n_seeds": len(recs),
            "coarse_macro_f1_shared7": _mean_std([r["coarse_macro_f1_shared7"] for r in recs]),
            "frozen_2017_op": _agg_op("frozen_2017_op"),
            "recal_2018_op": _agg_op("recal_2018_op"),
        }

    out_payload = {
        "source_dataset": "cic2017",
        "target_dataset": "cic2018_eval",
        "seeds": seeds,
        "coarse_names": coarse_names,
        "methods": summary_methods,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(out_payload, handle, indent=2)
    print(f"Saved cross-year drift summary to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
