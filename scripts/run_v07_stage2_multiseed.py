"""Stage 2 (v0.7): Single-model HD-CAT multi-seed re-run, significance, ablations, and holdout (7 baselines frozen)."""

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
    _build_neural_architecture,
    _predict_probs_batched,
    _select_caa_subset,
)
from scripts.run_v06_stage0_reeval import _mean_std, _multiscale_cpgd, _reeval_single_model
from scripts.run_v07_stage1_val_gate import train_hdcat_model
from src.attacks.tb_adapter import run_caa_attack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import (
    calibrate_threshold,
    calibrate_threshold_for_target_dr,
    cluster_bootstrap_fpr_ci,
    exact_binomial_ci,
)
from src.eval.latency import benchmark_cpu_batch_throughput
from src.eval.metrics import compute_evasion_metrics, compute_minority_recall, compute_union_evasion
from src.models.backbones import MLP
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime

ALL_8_SLUGS = {
    "Undefended": "undefended",
    "DAE": "dae",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "CFA": "cfa",
    "Feature-Masking": "feature_masking",
    "LightGBM-Adv": "lightgbm_adv",
    "ProtoGuard": "protoguard",
}


def _load_locked_cfg() -> dict[str, Any]:
    gate_p = PROJECT_ROOT / "results" / "logs" / "v07_stage1_val_gate.json"
    gate = json.loads(gate_p.read_text(encoding="utf-8"))
    sel = gate.get("selected_config", {})
    if not sel.get("gate_passed", False):
        raise RuntimeError(f"Stage 1 validation gate has not passed yet: {sel}")
    return sel


def _eval_full_protoguard_seed(
    model: torch.nn.Module,
    dataset: str,
    spec: Any,
    repair_op: Any,
    cpu_rep: Any,
    norm: FixedAffineNorm,
    cal_x_benign: torch.Tensor,
    test_ds: ParquetFlowDataset,
    test_b_groups: np.ndarray | None,
    strat_x: torch.Tensor,
    strat_y: np.ndarray,
    caa_sub_x: torch.Tensor,
    caa_sub_y: np.ndarray,
    caa_in_strat_idx: np.ndarray,
    x_ref_np: np.ndarray,
    benign_idx: int,
    minority_classes: list[int],
    class_weights_pop: dict[int, int],
    device: torch.device,
    eval_bs: int,
    step_size_scale: float,
    train_seconds: float,
    seed: int,
    per_sample_out: Path,
    locked_cfg: dict[str, Any],
    n_jobs: int = 4,
) -> dict[str, Any]:
    cal_sc = 1.0 - _predict_probs_batched(model, cal_x_benign, device, eval_bs)[:, benign_idx]
    tau_001, cal_fp_001, n_b_cal = calibrate_threshold(cal_sc, target_fpr=0.001)
    tau_010, cal_fp_010, _ = calibrate_threshold(cal_sc, target_fpr=0.01)

    test_probs = _predict_probs_batched(model, test_ds.x, device, eval_bs)
    test_y_np = test_ds.y.numpy()
    test_sc = 1.0 - test_probs[:, benign_idx]
    test_b_mask = test_y_np == benign_idx
    test_b_sc = test_sc[test_b_mask]
    clean_macro_f1 = float(f1_score(test_y_np, np.argmax(test_probs, axis=1), average="macro"))

    fpr_ci_001 = exact_binomial_ci(int((test_b_sc >= tau_001).sum()), len(test_b_sc), 0.95)
    cluster_ci_001 = (
        cluster_bootstrap_fpr_ci(test_b_sc, test_b_groups, tau_001, n_boot=300, seed=seed)
        if test_b_groups is not None
        else None
    )
    clean_001 = compute_evasion_metrics(test_y_np, test_sc, test_sc, tau=tau_001, benign_idx=benign_idx)
    min_001 = compute_minority_recall(test_y_np, test_probs, tau=tau_001, benign_idx=benign_idx, minority_classes=minority_classes)

    fpr_ci_010 = exact_binomial_ci(int((test_b_sc >= tau_010).sum()), len(test_b_sc), 0.95)
    clean_010 = compute_evasion_metrics(test_y_np, test_sc, test_sc, tau=tau_010, benign_idx=benign_idx)
    min_010 = compute_minority_recall(test_y_np, test_probs, tau=tau_010, benign_idx=benign_idx, minority_classes=minority_classes)

    tau95, _, _ = calibrate_threshold_for_target_dr(test_sc[test_y_np != benign_idx], target_dr=0.95)
    tau99, _, _ = calibrate_threshold_for_target_dr(test_sc[test_y_np != benign_idx], target_dr=0.99)
    fixed_dr95 = exact_binomial_ci(int((test_b_sc >= tau95).sum()), len(test_b_sc), 0.95)
    fixed_dr99 = exact_binomial_ci(int((test_b_sc >= tau99).sum()), len(test_b_sc), 0.95)

    res_001 = _reeval_single_model(
        model=model,
        spec=spec,
        repair_op=repair_op,
        cpu_rep=cpu_rep,
        norm=norm,
        strat_x=strat_x,
        strat_y=strat_y,
        caa_sub_x=caa_sub_x,
        caa_sub_y=caa_sub_y,
        caa_in_strat_idx=caa_in_strat_idx,
        x_ref_np=x_ref_np,
        benign_idx=benign_idx,
        class_weights_pop=class_weights_pop,
        device=device,
        eval_bs=eval_bs,
        step_size_scale=step_size_scale,
        tau_001=tau_001,
        seed=seed,
        per_sample_out=per_sample_out,
        n_jobs=n_jobs,
    )

    # Recompute exact 1% FPR evasion on same per-sample adversarial scores at tau_010
    ps_tbl = pq.read_table(per_sample_out)
    ps_y = ps_tbl["true_class"].to_numpy()
    ps_clean = ps_tbl["clean_score"].to_numpy()
    ps_caa = ps_tbl["caa_score"].to_numpy()
    ps_cpgd = ps_tbl["cpgd_score"].to_numpy()
    ps_mov = ps_tbl["moeva2_score"].to_numpy()
    caa_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(ps_y)}

    caa_1 = compute_evasion_metrics(ps_y, ps_clean, ps_caa, tau=tau_010, benign_idx=benign_idx, class_weights_pop=caa_pop)
    cpgd_1 = compute_evasion_metrics(ps_y, ps_clean, ps_cpgd, tau=tau_010, benign_idx=benign_idx, class_weights_pop=caa_pop)
    mov_1 = compute_evasion_metrics(ps_y, ps_clean, ps_mov, tau=tau_010, benign_idx=benign_idx, class_weights_pop=caa_pop)
    uni_1 = compute_union_evasion(
        ps_y, ps_clean, {"caa": ps_caa, "cpgd": ps_cpgd}, tau=tau_010, benign_idx=benign_idx, class_weights_pop=caa_pop
    )
    assert uni_1["ER_all"] + 1e-12 >= max(caa_1["ER_all"], cpgd_1["ER_all"])
    assert uni_1["ER_conditional"] + 1e-12 >= max(caa_1["ER_conditional"], cpgd_1["ER_conditional"])

    return {
        "method": "ProtoGuard",
        "trainer": "hd_cat_v07",
        "hd_cat_config": locked_cfg,
        "dataset": dataset,
        "seed": seed,
        "train_seconds": float(train_seconds),
        "attack_both_fpr_dedicated": False,
        "clean_macro_f1": clean_macro_f1,
        "default_argmax_macro_f1": clean_macro_f1,
        "n_b_cal": int(n_b_cal),
        "tau_0.1pct": float(tau_001),
        "cal_fp_0.1pct": int(cal_fp_001),
        "tau_1pct": float(tau_010),
        "cal_fp_1pct": int(cal_fp_010),
        "fixed_dr95_test_fpr": fixed_dr95,
        "fixed_dr99_test_fpr": fixed_dr99,
        "fpr_0.1pct": {
            "test_fpr_ci": fpr_ci_001,
            "test_cluster_fpr_ci": cluster_ci_001,
            "DR_clean": float(clean_001["DR_clean"]),
            "minority_alert_recall": float(min_001["minority_alert_recall"]),
            "minority_fine_recall": float(min_001["minority_fine_recall"]),
            **res_001,
        },
        "fpr_1pct": {
            "test_fpr_ci": fpr_ci_010,
            "DR_clean": float(clean_010["DR_clean"]),
            "minority_alert_recall": float(min_010["minority_alert_recall"]),
            "minority_fine_recall": float(min_010["minority_fine_recall"]),
            "caa": caa_1,
            "cpgd_sub": cpgd_1,
            "cpgd_full": cpgd_1,
            "union": uni_1,
            "moeva2_score_bb": mov_1,
        },
    }


def _aggregate_protoguard_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
    f0_block: dict[str, Any] = {
        "clean_macro_f1": _mean_std([float(r["clean_macro_f1"]) for r in recs]),
        "test_fpr": _mean_std([float(r["fpr_0.1pct"]["test_fpr_ci"]["fpr"]) for r in recs]),
        "DR_clean": _mean_std([float(r["fpr_0.1pct"]["DR_clean"]) for r in recs]),
        "minority_alert_recall": _mean_std([float(r["fpr_0.1pct"]["minority_alert_recall"]) for r in recs]),
        "minority_fine_recall": _mean_std([float(r["fpr_0.1pct"]["minority_fine_recall"]) for r in recs]),
        "fixed_dr95_test_fpr": _mean_std([float(r["fixed_dr95_test_fpr"]["fpr"]) for r in recs]),
        "fixed_dr99_test_fpr": _mean_std([float(r["fixed_dr99_test_fpr"]["fpr"]) for r in recs]),
    }
    key_map = (
        ("moeva2_er_all", ("moeva2_score_bb", "ER_all")),
        ("moeva2_er_all_micro_pop", ("moeva2_score_bb", "ER_all_micro_pop")),
        ("moeva2_er_cond", ("moeva2_score_bb", "ER_conditional")),
        ("moeva2_er_cond_micro_pop", ("moeva2_score_bb", "ER_conditional_micro_pop")),
        ("cpgd_full_er_all", ("cpgd_full", "ER_all")),
        ("cpgd_full_er_all_micro_pop", ("cpgd_full", "ER_all_micro_pop")),
        ("cpgd_sub_er_all", ("cpgd_sub", "ER_all")),
        ("cpgd_sub_er_cond", ("cpgd_sub", "ER_conditional")),
        ("cpgd_sub_er_cond_micro_pop", ("cpgd_sub", "ER_conditional_micro_pop")),
        ("caa_er_all", ("caa", "ER_all")),
        ("caa_er_all_micro_pop", ("caa", "ER_all_micro_pop")),
        ("caa_er_all_macro_pop", ("caa", "ER_all_macro_pop")),
        ("caa_er_cond", ("caa", "ER_conditional")),
        ("caa_er_cond_micro_pop", ("caa", "ER_conditional_micro_pop")),
        ("caa_er_cond_macro_pop", ("caa", "ER_conditional_macro_pop")),
        ("union_er_all", ("union", "ER_all")),
        ("union_er_all_micro_pop", ("union", "ER_all_micro_pop")),
        ("union_er_cond", ("union", "ER_conditional")),
        ("union_er_cond_micro_pop", ("union", "ER_conditional_micro_pop")),
    )
    for out_k, (p1, p2) in key_map:
        f0_block[out_k] = _mean_std([float(r["fpr_0.1pct"][p1][p2]) for r in recs])

    assert f0_block["union_er_all"]["mean"] + 1e-12 >= max(f0_block["caa_er_all"]["mean"], f0_block["cpgd_sub_er_all"]["mean"])
    assert f0_block["union_er_cond"]["mean"] + 1e-12 >= max(f0_block["caa_er_cond"]["mean"], f0_block["cpgd_sub_er_cond"]["mean"])

    f1_block: dict[str, Any] = {
        "test_fpr": _mean_std([float(r["fpr_1pct"]["test_fpr_ci"]["fpr"]) for r in recs]),
        "DR_clean": _mean_std([float(r["fpr_1pct"]["DR_clean"]) for r in recs]),
        "minority_alert_recall": _mean_std([float(r["fpr_1pct"]["minority_alert_recall"]) for r in recs]),
        "minority_fine_recall": _mean_std([float(r["fpr_1pct"]["minority_fine_recall"]) for r in recs]),
        "moeva2_er_all": _mean_std([float(r["fpr_1pct"]["moeva2_score_bb"]["ER_all"]) for r in recs]),
        "cpgd_full_er_all": _mean_std([float(r["fpr_1pct"]["cpgd_full"]["ER_all"]) for r in recs]),
        "caa_er_all": _mean_std([float(r["fpr_1pct"]["caa"]["ER_all"]) for r in recs]),
        "caa_er_cond": _mean_std([float(r["fpr_1pct"]["caa"]["ER_conditional"]) for r in recs]),
        "union_er_all": _mean_std([float(r["fpr_1pct"]["union"]["ER_all"]) for r in recs]),
        "union_er_cond": _mean_std([float(r["fpr_1pct"]["union"]["ER_conditional"]) for r in recs]),
    }
    return {
        "n_seeds": len(recs),
        "train_seconds_mean": float(np.mean([float(r["train_seconds"]) for r in recs])),
        "fpr_0.1pct": f0_block,
        "fpr_1pct": f1_block,
    }


def _refresh_fpr_1pct_and_lgbm_micro(dataset: str, seeds: list[int]) -> None:
    """Recompute exact 1% FPR evasion for all 8 methods from per-sample Parquets and backfill LightGBM micro_pop."""
    sum_p = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    meta = json.loads((PROJECT_ROOT / "data" / "splits" / dataset / "split_metadata.json").read_text(encoding="utf-8"))
    benign_idx = int(meta["benign_label_id"])
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    log_dir = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}"
    ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / dataset

    # 1. Backfill LightGBM-Adv micro_pop fields if present in per-seed JSON
    lg_recs = [json.loads((log_dir / f"lightgbm_adv_seed{s}.json").read_text(encoding="utf-8")) for s in seeds if (log_dir / f"lightgbm_adv_seed{s}.json").exists()]
    if lg_recs and "LightGBM-Adv" in summary["methods"]:
        lg_f0 = summary["methods"]["LightGBM-Adv"]["fpr_0.1pct"]
        for out_k, (p1, p2) in (
            ("union_er_all_micro_pop", ("union", "ER_all_micro_pop")),
            ("union_er_cond_micro_pop", ("union", "ER_conditional_micro_pop")),
            ("tree_wb_er_all_micro_pop", ("tree_wb", "ER_all_micro_pop")),
        ):
            vals = [float(r["fpr_0.1pct"][p1][p2]) for r in lg_recs if p1 in r.get("fpr_0.1pct", {}) and p2 in r["fpr_0.1pct"][p1]]
            if vals:
                lg_f0[out_k] = _mean_std(vals)

    # 2. Recompute 1% FPR evasion for all methods that have per-sample Parquets
    for m, md in summary["methods"].items():
        slug = ALL_8_SLUGS.get(m)
        if not slug:
            continue
        caa_1_all, caa_1_cond, uni_1_all, uni_1_cond, mov_1_all = [], [], [], [], []
        for s in seeds:
            lp = log_dir / f"{slug}_seed{s}.json"
            pp = ps_dir / f"{slug}_seed{s}.parquet"
            if not lp.exists() or not pp.exists():
                continue
            tau_010 = float(json.loads(lp.read_text(encoding="utf-8"))["tau_1pct"])
            tbl = pq.read_table(pp)
            y = tbl["true_class"].to_numpy()
            clean = tbl["clean_score"].to_numpy()
            caa = tbl["caa_score"].to_numpy()
            cpgd = tbl["cpgd_score"].to_numpy()
            mov = tbl["moeva2_score"].to_numpy()
            pop = {int(c): class_weights_pop[int(c)] for c in np.unique(y)}
            caa_m = compute_evasion_metrics(y, clean, caa, tau=tau_010, benign_idx=benign_idx, class_weights_pop=pop)
            cpgd_m = compute_evasion_metrics(y, clean, cpgd, tau=tau_010, benign_idx=benign_idx, class_weights_pop=pop)
            mov_m = compute_evasion_metrics(y, clean, mov, tau=tau_010, benign_idx=benign_idx, class_weights_pop=pop)
            if m == "LightGBM-Adv":
                uni_m = compute_union_evasion(y, clean, {"wb": caa, "mov": mov, "tr": cpgd}, tau=tau_010, benign_idx=benign_idx, class_weights_pop=pop)
            else:
                uni_m = compute_union_evasion(y, clean, {"caa": caa, "cpgd": cpgd}, tau=tau_010, benign_idx=benign_idx, class_weights_pop=pop)
            caa_1_all.append(float(caa_m["ER_all"]))
            caa_1_cond.append(float(caa_m["ER_conditional"]))
            uni_1_all.append(float(uni_m["ER_all"]))
            uni_1_cond.append(float(uni_m["ER_conditional"]))
            mov_1_all.append(float(mov_m["ER_all"]))

        if caa_1_all and "fpr_1pct" in md:
            f1 = md["fpr_1pct"]
            f1["caa_er_all"] = _mean_std(caa_1_all)
            f1["caa_er_cond"] = _mean_std(caa_1_cond)
            f1["union_er_all"] = _mean_std(uni_1_all)
            f1["union_er_cond"] = _mean_std(uni_1_cond)
            f1["moeva2_er_all"] = _mean_std(mov_1_all)

    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Refreshed fpr_1pct & LightGBM micro_pop in {sum_p}", flush=True)


def run_dataset_main(dataset: str, seeds: list[int], summary_seeds: list[int], locked_cfg: dict[str, Any], device: torch.device, n_jobs: int) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / f"{dataset}.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_counts = np.bincount(train_ds.y.numpy(), minlength=num_classes)
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))
    batch_size = int(cfg["runtime"].get("train_batch_size", 1024))
    num_workers = int(cfg["runtime"].get("num_workers", 4))
    step_scale = float(tcfg.get("step_size_scale", 0.25))

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    test_b_groups = None
    if dataset in ("cic2017", "ciciot2023"):
        grp_col = pq.read_table(pq_path, columns=["session_group_id"])["session_group_id"].to_numpy()
        test_g = grp_col[splits["test_idx"]]
        test_b_groups = test_g[test_ds.y.numpy() == benign_idx]

    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / f"main_{dataset}"
    log_dir = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}"
    ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / dataset
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ps_dir.mkdir(parents=True, exist_ok=True)

    all_recs: dict[int, dict[str, Any]] = {}
    for s in seeds:
        ckpt_p = ckpt_dir / f"protoguard_seed{s}.pt"
        log_p = log_dir / f"protoguard_seed{s}.json"
        ps_p = ps_dir / f"protoguard_seed{s}.parquet"
        if ckpt_p.exists() and log_p.exists() and ps_p.exists():
            old = json.loads(log_p.read_text(encoding="utf-8"))
            if old.get("trainer") == "hd_cat_v07":
                all_recs[s] = old
                print(f"[{dataset} RESUME] ProtoGuard HD-CAT seed={s}", flush=True)
                continue

        mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg)
        mod, tr_s = train_hdcat_model(
            mod, train_ds, norm, repair_op, num_classes, benign_idx, class_counts, tcfg, device,
            batch_size, num_workers, seed=s,
            tau_la=locked_cfg["tau_la"], eta=locked_cfg["eta"], mu_ema=locked_cfg["mu_ema"],
            lambda_fine=locked_cfg["lambda_fine"], alpha_in=locked_cfg["alpha_in"], use_ema=True,
        )
        torch.save(mod.state_dict(), ckpt_p)
        rec = _eval_full_protoguard_seed(
            mod, dataset, spec, repair_op, cpu_rep, norm, cal_x_benign, test_ds, test_b_groups,
            strat_x, strat_y, caa_sub_x, caa_sub_y, caa_in_strat_idx, x_ref_np, benign_idx,
            minority_classes, class_weights_pop, device, eval_bs, step_scale, tr_s, s, ps_p, locked_cfg, n_jobs=n_jobs,
        )
        log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        all_recs[s] = rec
        f0 = rec["fpr_0.1pct"]
        print(
            f"[{dataset} HD-CAT s={s}] F1={rec['clean_macro_f1']:.4f} FPR={f0['test_fpr_ci']['fpr']*100:.3f}% "
            f"MinF={f0['minority_fine_recall']*100:.2f}% Union_unw={f0['union']['ER_conditional']*100:.2f}% "
            f"Union_mic={f0['union']['ER_conditional_micro_pop']*100:.2f}%",
            flush=True,
        )

    sum_p = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    summary["methods"]["ProtoGuard"] = _aggregate_protoguard_summary([all_recs[s] for s in summary_seeds])
    if dataset == "ciciot2023" and "same_hw_cpu_latency_seed42" in summary:
        mod42 = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg).to("cpu")
        mod42.load_state_dict(torch.load(ckpt_dir / "protoguard_seed42.pt", map_location="cpu", weights_only=True))
        mod42.eval()
        summary["same_hw_cpu_latency_seed42"]["ProtoGuard"]["cpu_8t_b256"] = benchmark_cpu_batch_throughput(
            mod42, test_ds.x[:256], n_threads=8, n_warmup=10, n_iters=60
        )
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _refresh_fpr_1pct_and_lgbm_micro(dataset, summary_seeds)


def run_mlp_cic2017(locked_cfg: dict[str, Any], device: torch.device, n_jobs: int) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_counts = np.bincount(train_ds.y.numpy(), minlength=num_classes)
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg.get("model", {}), **cfg.get("training", {}), "epochs": 12}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))
    batch_size = int(cfg["runtime"].get("train_batch_size", 1024))
    num_workers = int(cfg["runtime"].get("num_workers", 4))
    step_scale = float(tcfg.get("step_size_scale", 0.25))

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    grp_col = pq.read_table(pq_path, columns=["session_group_id"])["session_group_id"].to_numpy()
    test_b_groups = grp_col[splits["test_idx"]][test_ds.y.numpy() == benign_idx]
    strat_x, strat_y = strat_ds.x, strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "mlp_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "mlp_cic2017"
    ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / "mlp_cic2017"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ps_dir.mkdir(parents=True, exist_ok=True)

    recs: list[dict[str, Any]] = []
    for s in (42, 43, 44):
        ckpt_p = ckpt_dir / f"protoguard_seed{s}.pt"
        log_p = log_dir / f"protoguard_seed{s}.json"
        ps_p = ps_dir / f"protoguard_seed{s}.parquet"
        if ckpt_p.exists() and log_p.exists() and ps_p.exists():
            old = json.loads(log_p.read_text(encoding="utf-8"))
            if old.get("trainer") == "hd_cat_v07":
                recs.append(old)
                print(f"[MLP RESUME] ProtoGuard seed={s}", flush=True)
                continue

        mod = MLP(norm=norm, in_dim=len(spec.feature_names), num_classes=num_classes, hidden_dims=(256, 256, 128), dropout=0.15)
        mod, tr_s = train_hdcat_model(
            mod, train_ds, norm, repair_op, num_classes, benign_idx, class_counts, tcfg, device,
            batch_size, num_workers, seed=s,
            tau_la=locked_cfg["tau_la"], eta=locked_cfg["eta"], mu_ema=locked_cfg["mu_ema"],
            lambda_fine=locked_cfg["lambda_fine"], alpha_in=locked_cfg["alpha_in"], use_ema=True,
        )
        torch.save(mod.state_dict(), ckpt_p)
        rec = _eval_full_protoguard_seed(
            mod, "cic2017_mlp", spec, repair_op, cpu_rep, norm, cal_x_benign, test_ds, test_b_groups,
            strat_x, strat_y, caa_sub_x, caa_sub_y, caa_in_strat_idx, x_ref_np, benign_idx,
            minority_classes, class_weights_pop, device, eval_bs, step_scale, tr_s, s, ps_p, locked_cfg, n_jobs=n_jobs,
        )
        log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        recs.append(rec)
        print(f"[MLP HD-CAT s={s}] F1={rec['clean_macro_f1']:.4f} Union_cond={rec['fpr_0.1pct']['union']['ER_conditional']*100:.2f}%", flush=True)

    sum_p = PROJECT_ROOT / "results" / "logs" / "mlp_cic2017_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    agg = _aggregate_protoguard_summary(recs)
    f0 = agg["fpr_0.1pct"]
    # Keep both lowercase and legacy CamelCase keys for compatibility
    f0["cpgd_full_ER_all"] = f0["cpgd_full_er_all"]
    f0["caa_ER_all"] = f0["caa_er_all"]
    f0["caa_ER_micro_pop"] = f0["caa_er_all_micro_pop"]
    f0["union_ER_all"] = f0["union_er_all"]
    f0["moeva2_ER_all"] = f0["moeva2_er_all"]
    summary["methods"]["ProtoGuard"] = {
        "n_seeds": len(recs),
        "clean_macro_f1": f0["clean_macro_f1"],
        "fpr_0.1pct": f0,
    }
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Updated MLP summary at {sum_p}", flush=True)


def run_hdcat_ablations(locked_cfg: dict[str, Any], device: torch.device, n_jobs: int) -> None:
    variants = [
        ("HD_No_LA", {"tau_la": 0.0, "eta": locked_cfg["eta"], "mu_ema": locked_cfg["mu_ema"], "use_ema": True}),
        ("HD_Uniform_Omega", {"tau_la": locked_cfg["tau_la"], "eta": 0.0, "mu_ema": locked_cfg["mu_ema"], "use_ema": True}),
        ("HD_No_EMA", {"tau_la": locked_cfg["tau_la"], "eta": locked_cfg["eta"], "mu_ema": locked_cfg["mu_ema"], "use_ema": False}),
    ]
    out: dict[str, Any] = {"locked_config": locked_cfg, "seeds": [42, 43, 44], "datasets": {}}

    for ds in ("cic2017", "unsw_nb15"):
        cfg = yaml.safe_load((PROJECT_ROOT / "configs" / f"{ds}.yaml").read_text(encoding="utf-8"))
        spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
        repair_op = build_repair_operator(spec, compile_cuda=True)
        cpu_rep = build_repair_operator(spec, compile_cuda=False)
        meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
        splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
        pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

        train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
        cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
        test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
        strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
        norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
        benign_idx = int(meta["benign_label_id"])
        num_classes = int(meta["num_classes"])
        minority_classes = [int(x) for x in meta["minority_classes"]]
        class_counts = np.bincount(train_ds.y.numpy(), minlength=num_classes)
        class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
        tcfg = {**cfg.get("model", {}), **cfg.get("training", {})}
        eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))
        batch_size = int(cfg["runtime"].get("train_batch_size", 1024))
        num_workers = int(cfg["runtime"].get("num_workers", 4))
        step_scale = float(tcfg.get("step_size_scale", 0.25))

        cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
        test_b_groups = None
        if ds == "cic2017":
            grp_col = pq.read_table(pq_path, columns=["session_group_id"])["session_group_id"].to_numpy()
            test_b_groups = grp_col[splits["test_idx"]][test_ds.y.numpy() == benign_idx]
        strat_x, strat_y = strat_ds.x, strat_ds.y.numpy()
        caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
        x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

        # Reuse main ProtoGuard seeds 42..44 as HD_Full
        full_recs = [
            json.loads((PROJECT_ROOT / f"results/logs/main_{ds}/protoguard_seed{s}.json").read_text(encoding="utf-8"))
            for s in (42, 43, 44)
        ]
        ds_variants: dict[str, Any] = {"HD_Full": _aggregate_protoguard_summary(full_recs)}

        ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / f"v07_ablations_{ds}"
        log_dir = PROJECT_ROOT / "results" / "logs" / f"v07_ablations_{ds}"
        ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / f"v07_ablations_{ds}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        ps_dir.mkdir(parents=True, exist_ok=True)

        for vname, vp in variants:
            v_recs: list[dict[str, Any]] = []
            for s in (42, 43, 44):
                ckpt_p = ckpt_dir / f"{vname}_seed{s}.pt"
                log_p = log_dir / f"{vname}_seed{s}.json"
                ps_p = ps_dir / f"{vname}_seed{s}.parquet"
                if ckpt_p.exists() and log_p.exists() and ps_p.exists():
                    old = json.loads(log_p.read_text(encoding="utf-8"))
                    if old.get("trainer") == "hd_cat_v07":
                        v_recs.append(old)
                        print(f"[{ds} Abl RESUME] {vname} s={s}", flush=True)
                        continue
                mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg)
                mod, tr_s = train_hdcat_model(
                    mod, train_ds, norm, repair_op, num_classes, benign_idx, class_counts, tcfg, device,
                    batch_size, num_workers, seed=s,
                    tau_la=vp["tau_la"], eta=vp["eta"], mu_ema=vp["mu_ema"],
                    lambda_fine=locked_cfg["lambda_fine"], alpha_in=locked_cfg["alpha_in"], use_ema=vp["use_ema"],
                )
                torch.save(mod.state_dict(), ckpt_p)
                rec = _eval_full_protoguard_seed(
                    mod, ds, spec, repair_op, cpu_rep, norm, cal_x_benign, test_ds, test_b_groups,
                    strat_x, strat_y, caa_sub_x, caa_sub_y, caa_in_strat_idx, x_ref_np, benign_idx,
                    minority_classes, class_weights_pop, device, eval_bs, step_scale, tr_s, s, ps_p,
                    {**locked_cfg, **vp}, n_jobs=n_jobs,
                )
                log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                v_recs.append(rec)
                print(
                    f"[{ds} Abl {vname} s={s}] F1={rec['clean_macro_f1']:.4f} "
                    f"MinF={rec['fpr_0.1pct']['minority_fine_recall']*100:.2f}% "
                    f"Union_cond={rec['fpr_0.1pct']['union']['ER_conditional']*100:.2f}%",
                    flush=True,
                )
            ds_variants[vname] = _aggregate_protoguard_summary(v_recs)
        out["datasets"][ds] = ds_variants

    abl_out_p = PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json"
    abl_out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved HD-CAT ablations to {abl_out_p}", flush=True)

    # Also update ProtoGuard_Full reference in legacy ablations_cic2017_summary.json
    leg_p = PROJECT_ROOT / "results" / "logs" / "ablations_cic2017_summary.json"
    leg = json.loads(leg_p.read_text(encoding="utf-8"))
    hd_cic = out["datasets"]["cic2017"]["HD_Full"]
    f0 = hd_cic["fpr_0.1pct"]
    leg["references"]["ProtoGuard_Full"] = {
        "n_seeds": 3,
        "clean_macro_f1": f0["clean_macro_f1"],
        "fixed_dr95_test_fpr": f0["fixed_dr95_test_fpr"],
        "fixed_dr99_test_fpr": f0["fixed_dr99_test_fpr"],
        "fpr_0.1pct": {
            "test_fpr": f0["test_fpr"],
            "DR_clean": f0["DR_clean"],
            "minority_alert_recall": f0["minority_alert_recall"],
            "minority_fine_recall": f0["minority_fine_recall"],
            "cpgd_full_ER_all": f0["cpgd_full_er_all"],
            "caa_ER_all": f0["caa_er_all"],
            "caa_ER_micro_pop": f0["caa_er_all_micro_pop"],
            "caa_ER_macro_pop": f0["caa_er_all_macro_pop"],
            "union_ER_all": f0["union_er_all"],
            "moeva2_ER_all": f0["moeva2_er_all"],
            "caa_ER_cond": f0["caa_er_cond"],
            "cpgd_sub_ER_all": f0["cpgd_sub_er_all"],
            "cpgd_sub_ER_cond": f0["cpgd_sub_er_cond"],
            "union_ER_cond": f0["union_er_cond"],
            "moeva2_ER_cond": f0["moeva2_er_cond"],
        },
    }
    leg_p.write_text(json.dumps(leg, indent=2), encoding="utf-8")
    print(f"Updated ProtoGuard_Full reference in {leg_p}", flush=True)


def run_holdout_protoguard(device: torch.device, n_jobs: int) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    grp_all = pq.read_table(pq_path, columns=["session_group_id"])["session_group_id"].to_numpy()
    lbl_all = pq.read_table(pq_path, columns=["label_id"])["label_id"].to_numpy()
    test_idx = splits["test_idx"]
    strat_idx = splits["stratified_mal_test_idx"]
    used_groups = set(int(g) for g in np.unique(grp_all[strat_idx]))

    tier1_man = PROJECT_ROOT / "data" / "processed_pcaps" / "cic2017_tier1" / "manifest.json"
    if tier1_man.exists():
        man = json.loads(tier1_man.read_text(encoding="utf-8"))
        used_groups.update(int(r["session_group_id"]) for r in man.get("flows", []))

    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}

    rng = np.random.default_rng(7777)
    test_disjoint_mask = np.array([int(grp_all[i]) not in used_groups for i in test_idx], dtype=bool)
    disjoint_test_idx = test_idx[test_disjoint_mask]
    disjoint_y = lbl_all[disjoint_test_idx]

    hold_ben = disjoint_test_idx[disjoint_y == benign_idx]
    if len(hold_ben) > 50_000:
        hold_ben = np.sort(rng.choice(hold_ben, size=50_000, replace=False))

    hold_mal_parts: list[np.ndarray] = []
    for c_id in sorted(int(c) for c in np.unique(disjoint_y) if int(c) != benign_idx):
        c_arr = disjoint_test_idx[disjoint_y == c_id]
        if len(c_arr) > 150:
            c_arr = np.sort(rng.choice(c_arr, size=150, replace=False))
        hold_mal_parts.append(c_arr)
    hold_mal = np.sort(np.concatenate(hold_mal_parts))
    hold_all = np.sort(np.concatenate([hold_ben, hold_mal]))

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    hold_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=hold_all)
    hold_mal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=hold_mal)
    norm = FixedAffineNorm.from_data(train_ds.x, mode="standard")
    tcfg = {**cfg["model"], **cfg["training"]}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    hold_y = hold_ds.y.numpy()
    hold_mal_x, hold_mal_y = hold_mal_ds.x, hold_mal_ds.y.numpy()
    caa_sub_x, caa_sub_y, _ = _select_caa_subset(hold_mal_x, hold_mal_y, max_per_class=20, seed=7777)
    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    step_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "main_cic2017"
    recs: list[dict[str, float]] = []
    for s in (42, 43, 44, 45, 46):
        tau = float(json.loads((log_dir / f"protoguard_seed{s}.json").read_text(encoding="utf-8"))["tau_0.1pct"])
        mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg).to(device)
        mod.load_state_dict(torch.load(ckpt_dir / f"protoguard_seed{s}.pt", map_location=device, weights_only=True))
        mod.eval()

        probs = _predict_probs_batched(mod, hold_ds.x, device, eval_bs)
        sc_all = 1.0 - probs[:, benign_idx]
        fpr_h = float((sc_all[hold_y == benign_idx] >= tau).mean())
        dr_h = float((sc_all[hold_y != benign_idx] >= tau).mean())
        f1_h = float(f1_score(hold_y, np.argmax(probs, axis=1), average="macro"))
        mr_h = compute_minority_recall(hold_y, probs, tau=tau, benign_idx=benign_idx, minority_classes=minority_classes)

        clean_sub = 1.0 - _predict_probs_batched(mod, caa_sub_x, device, eval_bs)[:, benign_idx]
        cpgd_sc = _multiscale_cpgd(mod, caa_sub_x, repair_op, benign_idx, step_vec, device, eval_bs, s, steps=30)
        x_caa, _ = run_caa_attack(mod, caa_sub_x, cpu_rep, spec, benign_idx=benign_idx, tau=tau, x_ref=x_ref_np, eps=1.0, steps=30, n_restarts=3, n_gen=10, n_offsprings=20, n_jobs=n_jobs, seed=s)
        caa_sc = 1.0 - _predict_probs_batched(mod, torch.from_numpy(x_caa), device, eval_bs)[:, benign_idx]
        un_m = compute_union_evasion(caa_sub_y, clean_sub, {"caa": caa_sc, "cpgd": cpgd_sc}, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        wb_m = compute_evasion_metrics(caa_sub_y, clean_sub, caa_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        cpgd_m = compute_evasion_metrics(caa_sub_y, clean_sub, cpgd_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        recs.append({
            "clean_macro_f1": f1_h,
            "test_fpr": fpr_h,
            "DR_clean": dr_h,
            "minority_alert_recall": float(mr_h["minority_alert_recall"]),
            "minority_fine_recall": float(mr_h["minority_fine_recall"]),
            "wb_or_caa_er_cond": float(wb_m["ER_conditional"]),
            "cpgd_er_cond": float(cpgd_m["ER_conditional"]),
            "union_er_cond": float(un_m["ER_conditional"]),
            "union_er_all": float(un_m["ER_all"]),
        })

    hold_p = PROJECT_ROOT / "results" / "logs" / "independent_holdout_verification.json"
    hold_payload = json.loads(hold_p.read_text(encoding="utf-8"))
    hold_payload["methods"]["ProtoGuard"] = {k: _mean_std([r[k] for r in recs]) for k in recs[0]}

    # Per-class support audit with explicit N/A for zero-support disjoint attack classes
    per_class_support: dict[str, Any] = {}
    for lbl_name, cid_raw in sorted(meta["label_map"].items(), key=lambda kv: int(kv[1])):
        cid = int(cid_raw)
        n_disjoint = int((disjoint_y == cid).sum())
        n_sampled = int((hold_y == cid).sum())
        per_class_support[lbl_name] = {
            "class_id": cid,
            "untouched_disjoint_test_flows": n_disjoint,
            "holdout_sampled_flows": n_sampled,
            "status": "evaluated" if n_sampled > 0 else "N/A (0 untouched session-disjoint test flows)",
        }
    hold_payload["per_class_support"] = per_class_support
    hold_p.write_text(json.dumps(hold_payload, indent=2), encoding="utf-8")
    print(f"Updated holdout verification with per_class_support at {hold_p}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 v0.7 HD-CAT multi-seed re-run.")
    parser.add_argument("--part", choices=["cic2017", "mlp", "unsw", "ciciot2023", "ablations", "holdout", "all"], default="all")
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    device = configure_runtime(max_threads=8)
    locked_cfg = _load_locked_cfg()
    print(f"Locked HD-CAT config: {locked_cfg}", flush=True)

    if args.part in ("cic2017", "all"):
        run_dataset_main("cic2017", list(range(42, 50)), [42, 43, 44, 45, 46], locked_cfg, device, args.n_jobs)
    if args.part in ("mlp", "all"):
        run_mlp_cic2017(locked_cfg, device, args.n_jobs)
    if args.part in ("unsw", "all"):
        run_dataset_main("unsw_nb15", [42, 43, 44, 45, 46], [42, 43, 44, 45, 46], locked_cfg, device, args.n_jobs)
    if args.part in ("ciciot2023", "all"):
        run_dataset_main("ciciot2023", [42, 43, 44], [42, 43, 44], locked_cfg, device, args.n_jobs)
    if args.part in ("ablations", "all"):
        run_hdcat_ablations(locked_cfg, device, args.n_jobs)
    if args.part in ("holdout", "all"):
        run_holdout_protoguard(device, args.n_jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
