"""Stage 1 (v0.6): LightGBM-Adv structured white-box attack, UNSW n=6 & matched-FPR pAUC audit, and independent holdout verification."""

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
from scipy import stats
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import (
    _build_neural_architecture,
    _evaluate_model,
    _predict_probs_batched,
    _select_caa_subset,
    _summarize_all,
)
from scripts.run_p1_optimizations import _agg_mean_std, _train_unsw_ac_trades
from scripts.run_problem_space_and_cost import _compute_cost_stats
from scripts.run_v06_stage0_reeval import _export_per_sample, _multiscale_cpgd, _reeval_single_model
from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_moeva2_attack
from src.attacks.tree_attack import TreeThresholdConstrainedAttack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import calibrate_threshold, cluster_bootstrap_fpr_ci, exact_binomial_ci
from src.eval.metrics import compute_evasion_metrics, compute_minority_recall, compute_union_evasion
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime


def _eval_lgbm_dataset(dataset: str, device: torch.device, n_jobs: int = 4) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / f"{dataset}.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    caa_sub_np = caa_sub_x.numpy()
    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    step_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)
    test_y = test_ds.y.numpy()

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / f"main_{dataset}"
    log_dir = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}"

    recs: list[dict[str, Any]] = []
    for s in (42, 43, 44, 45, 46):
        lgbm = LightGBMAdvClassifier.load(ckpt_dir / f"lightgbm_adv_seed{s}.joblib")
        log_p = log_dir / f"lightgbm_adv_seed{s}.json"
        ps_p = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / dataset / f"lightgbm_adv_seed{s}.parquet"
        rec = json.loads(log_p.read_text(encoding="utf-8"))
        if ps_p.exists() and "tree_wb" in rec.get("fpr_0.1pct", {}):
            recs.append(rec)
            continue
        tau = float(rec["tau_0.1pct"])

        if "default_argmax_macro_f1" not in rec:
            tp = lgbm.predict_proba(test_ds.x.numpy())
            rec["default_argmax_macro_f1"] = float(f1_score(test_y, np.argmax(tp, axis=1), average="macro"))

        clean_sc = 1.0 - lgbm.predict_proba(caa_sub_np)[:, benign_idx]

        # 1) Structured White-Box Threshold Attack
        tree_atk = TreeThresholdConstrainedAttack(lgbm, cpu_rep, spec, benign_idx=benign_idx, max_passes=3, n_joint_jumps=30, seed=s)
        x_wb, _ = tree_atk.attack(caa_sub_np)
        wb_sc = 1.0 - lgbm.predict_proba(x_wb)[:, benign_idx]

        # 2) Repaired Score-BB MoEvA2
        x_mov, _ = run_moeva2_attack(
            model=lgbm,
            x_mal_phys=caa_sub_np,
            repair_op=cpu_rep,
            spec=spec,
            benign_idx=benign_idx,
            tau=tau,
            x_ref=x_ref_np,
            norm="Linf",
            n_gen=15,
            n_pop=25,
            n_offsprings=25,
            n_jobs=n_jobs,
            seed=s,
        )
        mov_sc = 1.0 - lgbm.predict_proba(x_mov)[:, benign_idx]

        # 3) Cross-architecture C-PGD transfer from Undefended + ProtoGuard
        tr_sc = np.full(len(caa_sub_y), np.inf, dtype=np.float64)
        for m_name, fname in (("Undefended", f"undefended_seed{s}.pt"), ("ProtoGuard", f"protoguard_seed{s}.pt")):
            if not (ckpt_dir / fname).exists():
                continue
            surr = _build_neural_architecture(m_name, norm, spec, num_classes, tcfg).to(device)
            surr.load_state_dict(torch.load(ckpt_dir / fname, map_location=device, weights_only=True))
            surr.eval()
            for r_idx, (r_init, s_scale) in enumerate([(True, 0.05), (True, 0.25), (False, 0.02)]):
                cpgd = DirectionAwareCPGD(
                    model=surr,
                    repair_op=repair_op,
                    benign_idx=benign_idx,
                    steps=40,
                    step_size=step_vec,
                    n_restarts=1,
                    objective="margin",
                    random_init=r_init,
                    use_feasible_scale=True,
                    projected_grad=False,
                    step_scale=s_scale,
                    seed=s + r_idx,
                )
                cand_np = cpgd.attack(caa_sub_x.to(device)).cpu().numpy()
                tr_sc = np.minimum(tr_sc, 1.0 - lgbm.predict_proba(cand_np)[:, benign_idx])

        wb_m = compute_evasion_metrics(caa_sub_y, clean_sc, wb_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        mov_m = compute_evasion_metrics(caa_sub_y, clean_sc, mov_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        tr_m = compute_evasion_metrics(caa_sub_y, clean_sc, tr_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        union_m = compute_union_evasion(
            caa_sub_y,
            clean_sc,
            {"tree_wb": wb_sc, "moeva2": mov_sc, "transfer": tr_sc},
            tau=tau,
            benign_idx=benign_idx,
            class_weights_pop=caa_sub_pop,
        )
        rec["fpr_0.1pct"]["tree_wb"] = wb_m
        rec["fpr_0.1pct"]["transfer_sub"] = tr_m
        rec["fpr_0.1pct"]["moeva2_score_bb"] = mov_m
        rec["fpr_0.1pct"]["union"] = union_m
        log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        _export_per_sample(
            PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / dataset / f"lightgbm_adv_seed{s}.parquet",
            sample_ids=caa_in_strat_idx,
            true_class=caa_sub_y,
            class_weights_pop=class_weights_pop,
            clean_score=clean_sc,
            caa_score=wb_sc,
            cpgd_score=tr_sc,
            moeva2_score=mov_sc,
            tau=tau,
        )
        recs.append(rec)
        print(
            f"[{dataset} LightGBM-Adv s={s}] TreeWB={wb_m['ER_all']*100:.2f}% (cond={wb_m['ER_conditional']*100:.2f}%) | "
            f"MoEvA2={mov_m['ER_all']*100:.2f}% | Tr={tr_m['ER_all']*100:.2f}% | Union={union_m['ER_all']*100:.2f}%",
            flush=True,
        )

    # Patch main summary JSON for LightGBM-Adv
    sum_p = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    f0 = summary["methods"]["LightGBM-Adv"]["fpr_0.1pct"]
    for sk, (p1, p2) in (
        ("tree_wb_er_all", ("tree_wb", "ER_all")),
        ("tree_wb_er_cond", ("tree_wb", "ER_conditional")),
        ("tree_wb_er_cond_micro_pop", ("tree_wb", "ER_conditional_micro_pop")),
        ("moeva2_er_all", ("moeva2_score_bb", "ER_all")),
        ("moeva2_er_cond", ("moeva2_score_bb", "ER_conditional")),
        ("moeva2_er_cond_micro_pop", ("moeva2_score_bb", "ER_conditional_micro_pop")),
        ("union_er_all", ("union", "ER_all")),
        ("union_er_cond", ("union", "ER_conditional")),
        ("union_er_cond_micro_pop", ("union", "ER_conditional_micro_pop")),
    ):
        vals = [float(r["fpr_0.1pct"][p1][p2]) for r in recs]
        f0[sk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
    assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["tree_wb_er_all"]["mean"], f0["moeva2_er_all"]["mean"])
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Patched LightGBM-Adv summary in {sum_p}", flush=True)


def run_lgbm_wb_and_cost(device: torch.device, n_jobs: int = 4) -> None:
    _eval_lgbm_dataset("cic2017", device, n_jobs=n_jobs)
    _eval_lgbm_dataset("unsw_nb15", device, n_jobs=n_jobs)

    # Also upgrade CIC-IDS2017 cost curve with TreeWB + MoEvA2 + Transfer across 6 budget levels
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    tcfg = {**cfg["model"], **cfg["training"]}
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}

    lgbm = LightGBMAdvClassifier.load(PROJECT_ROOT / "results/checkpoints/main_cic2017/lightgbm_adv_seed42.joblib")
    tau = float(json.loads((PROJECT_ROOT / "results/logs/main_cic2017/lightgbm_adv_seed42.json").read_text(encoding="utf-8"))["tau_0.1pct"])
    surrogates = []
    for m_name, fname in (("Undefended", "undefended_seed42.pt"), ("ProtoGuard", "protoguard_seed42.pt")):
        mod = _build_neural_architecture(m_name, norm, spec, num_classes, tcfg).to(device)
        mod.load_state_dict(torch.load(PROJECT_ROOT / "results/checkpoints/main_cic2017" / fname, map_location=device, weights_only=True))
        surrogates.append(mod.eval())

    sub_x, sub_y, _ = _select_caa_subset(strat_ds.x, strat_ds.y.numpy(), max_per_class=25, seed=2025)
    sub_np = sub_x.numpy()
    sub_dev = sub_x.to(device)
    sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(sub_y)}
    dos_ids = {int(meta["label_map"][lbl]) for lbl in ("DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS Slowloris") if lbl in meta["label_map"]}
    dos_mask = np.isin(sub_y, list(dos_ids))
    dos_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(sub_y[dos_mask])}

    clean_sc = 1.0 - lgbm.predict_proba(sub_np)[:, benign_idx]
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    step_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    curves: list[dict[str, Any]] = []
    first_50_all: float | str = "not_reached_in_tested_range"
    first_50_dos: float | str = "not_reached_in_tested_range"
    for scale in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
        if scale == 0.0:
            best_adv_np, best_sc = sub_np, clean_sc
        else:
            bcfg = {bk: bv * float(scale) for bk, bv in repair_op.default_budget.items()}
            best_sc = clean_sc.copy()
            best_adv_np = sub_np.copy()

            x_wb, _ = TreeThresholdConstrainedAttack(lgbm, cpu_rep, spec, benign_idx=benign_idx, budget_cfg=bcfg, max_passes=3, n_joint_jumps=30, seed=42).attack(sub_np)
            sc_wb = 1.0 - lgbm.predict_proba(x_wb)[:, benign_idx]
            better = sc_wb < best_sc
            if better.any():
                best_sc = np.where(better, sc_wb, best_sc)
                best_adv_np[better] = x_wb[better]

            x_bb, _ = run_moeva2_attack(lgbm, sub_np, cpu_rep, spec, benign_idx=benign_idx, tau=tau, x_ref=x_ref_np, budget_cfg=bcfg, n_gen=10, n_pop=20, n_offsprings=20, n_jobs=n_jobs, seed=42)
            sc_bb = 1.0 - lgbm.predict_proba(x_bb)[:, benign_idx]
            better = sc_bb < best_sc
            if better.any():
                best_sc = np.where(better, sc_bb, best_sc)
                best_adv_np[better] = x_bb[better]

            for s_idx, surr in enumerate(surrogates):
                for r_idx, (r_init, s_scale) in enumerate([(True, 0.05), (True, 0.25), (True, 1.0)]):
                    cand_np = DirectionAwareCPGD(
                        surr, repair_op, benign_idx=benign_idx, budget_cfg=bcfg, steps=30, step_size=step_vec,
                        n_restarts=1, objective="margin", random_init=r_init, use_feasible_scale=True,
                        projected_grad=False, step_scale=s_scale, seed=42 + 10 * s_idx + r_idx,
                    ).attack(sub_dev).cpu().numpy()
                    sc_tr = 1.0 - lgbm.predict_proba(cand_np)[:, benign_idx]
                    better = sc_tr < best_sc
                    if better.any():
                        best_sc = np.where(better, sc_tr, best_sc)
                        best_adv_np[better] = cand_np[better]

        em_all = compute_evasion_metrics(sub_y, clean_sc, best_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=sub_pop)
        em_dos = compute_evasion_metrics(sub_y[dos_mask], clean_sc[dos_mask], best_sc[dos_mask], tau=tau, benign_idx=benign_idx, class_weights_pop=dos_pop)
        c_stats = _compute_cost_stats(sub_np, best_adv_np, spec)
        if first_50_all == "not_reached_in_tested_range" and em_all["ER_all"] >= 0.5:
            first_50_all = float(scale)
        if first_50_dos == "not_reached_in_tested_range" and em_dos["ER_all"] >= 0.5:
            first_50_dos = float(scale)
        curves.append({
            "budget_scale": float(scale), "ER_all": float(em_all["ER_all"]), "ER_conditional": float(em_all["ER_conditional"]),
            "ER_all_micro_pop": float(em_all["ER_all_micro_pop"]), "ER_dos": float(em_dos["ER_all"]), **c_stats,
        })

    cost_p = PROJECT_ROOT / "results" / "logs" / "evasion_cost_curves_cic2017.json"
    cost_d = json.loads(cost_p.read_text(encoding="utf-8"))
    cost_d["methods"].pop("LightGBM-Adv (BB+Transfer)", None)
    cost_d["methods"]["LightGBM-Adv (TreeWB+BB+Tr)"] = {
        "first_budget_reaching_50pct_ER_all": first_50_all,
        "first_budget_reaching_50pct_ER_dos": first_50_dos,
        "levels": curves,
    }
    cost_p.write_text(json.dumps(cost_d, indent=2), encoding="utf-8")
    print(f"[LightGBM-Adv TreeWB+BB+Tr Cost] ER_all={[round(x['ER_all'], 4) for x in curves]}", flush=True)


def run_matched_fpr_and_unsw_n6(device: torch.device, n_jobs: int = 4) -> None:
    """Task 1.2: UNSW n=6 ablations, cal vs test KS shift audit, continuous matched-FPR pAUC, and extreme-FPR CIs."""
    # 1) Expand UNSW-NB15 ablations to n=6 (seeds 42..47)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "unsw_nb15.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    val_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["val_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_counts = np.bincount(train_ds.y.numpy(), minlength=num_classes)
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg["model"], **cfg["training"]}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    val_x_mal = val_ds.x[val_ds.y.numpy() != benign_idx]
    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

    abl_dir = PROJECT_ROOT / "results" / "checkpoints" / "ablations_unsw_nb15"
    abl_dir.mkdir(parents=True, exist_ok=True)
    ab_variants: dict[str, Any] = {}
    ab_models_for_pauc: dict[str, list[tuple[int, torch.nn.Module]]] = {
        "ProtoGuard_Full": [], "A1_Bidirectional": [], "A3_No_Suppress": []
    }
    train_times: dict[str, list[float]] = {"ProtoGuard_Full": [], "A1_Bidirectional": [], "A3_No_Suppress": []}
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    ps_unsw_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / "ablations_unsw_nb15"

    for vname, kw in (
        ("ProtoGuard_Full", {"unidirectional": True, "suppress_mode": "softplus"}),
        ("A1_Bidirectional", {"unidirectional": False, "suppress_mode": "softplus"}),
        ("A3_No_Suppress", {"unidirectional": True, "suppress_mode": "none", "k2": 0.0}),
    ):
        recs: list[dict[str, Any]] = []
        for s in (42, 43, 44, 45, 46, 47):
            is_main_pg = vname == "ProtoGuard_Full" and s <= 46
            ckpt_p = (
                PROJECT_ROOT / "results" / "checkpoints" / "main_unsw_nb15" / f"protoguard_seed{s}.pt"
                if is_main_pg
                else abl_dir / f"{vname}_seed{s}.pt"
            )
            log_p = (
                PROJECT_ROOT / "results" / "logs" / "main_unsw_nb15" / f"protoguard_seed{s}.json"
                if is_main_pg
                else abl_dir / f"{vname}_seed{s}.json"
            )
            if ckpt_p.exists() and log_p.exists():
                mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg).to(device)
                mod.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
                mod.eval()
                rec = json.loads(log_p.read_text(encoding="utf-8"))
                tr_s = float(rec.get("train_seconds", 0.0))
                if not is_main_pg:
                    res_001 = _reeval_single_model(
                        mod, spec, repair_op, cpu_rep, norm, strat_x, strat_y, caa_sub_x, caa_sub_y, caa_in_strat_idx,
                        x_ref_np, benign_idx, class_weights_pop, device, eval_bs, float(tcfg.get("step_size_scale", 0.25)),
                        float(rec["tau_0.1pct"]), s, ps_unsw_dir / f"{vname}_seed{s}.parquet", n_jobs=n_jobs
                    )
                    rec["fpr_0.1pct"].update(res_001)
                    log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            else:
                mod, tr_s = _train_unsw_ac_trades(
                    train_ds, norm, spec, repair_op, num_classes, benign_idx, class_counts, tcfg, device, seed=s, **kw
                )
                torch.save(mod.state_dict(), ckpt_p)
                rec = _evaluate_model(
                    method_name="ProtoGuard" if vname == "ProtoGuard_Full" else vname,
                    model=mod, train_sec=tr_s, spec=spec, repair_op=repair_op, norm=norm,
                    cal_x_benign=cal_x_benign, val_x_mal=val_x_mal, test_ds=test_ds,
                    strat_x=strat_x, strat_y=strat_y, caa_sub_x=caa_sub_x, caa_sub_y=caa_sub_y,
                    caa_in_strat_idx=caa_in_strat_idx, x_ref_np=x_ref_np, benign_idx=benign_idx,
                    minority_classes=minority_classes, class_weights_pop=class_weights_pop,
                    device=device, eval_bs=eval_bs, step_size_scale=float(tcfg.get("step_size_scale", 0.25)),
                    caa_n_jobs=n_jobs, moeva_n_jobs=n_jobs, attack_both_fpr=False, seed=s,
                )
                res_001 = _reeval_single_model(
                    mod, spec, repair_op, cpu_rep, norm, strat_x, strat_y, caa_sub_x, caa_sub_y, caa_in_strat_idx,
                    x_ref_np, benign_idx, class_weights_pop, device, eval_bs, float(tcfg.get("step_size_scale", 0.25)),
                    float(rec["tau_0.1pct"]), s, ps_unsw_dir / f"{vname}_seed{s}.parquet", n_jobs=n_jobs
                )
                rec["fpr_0.1pct"].update(res_001)
                log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")

            recs.append(rec)
            ab_models_for_pauc[vname].append((s, mod))
            train_times[vname].append(tr_s)

        ab_variants[vname] = {
            "clean_macro_f1": _agg_mean_std([r["clean_macro_f1"] for r in recs]),
            "train_seconds": _agg_mean_std(train_times[vname]),
            "fpr_0.1pct": {
                "test_fpr": _agg_mean_std([r["fpr_0.1pct"]["test_fpr_ci"]["fpr"] for r in recs]),
                "DR_clean": _agg_mean_std([r["fpr_0.1pct"]["DR_clean"] for r in recs]),
                "minority_alert_recall": _agg_mean_std([r["fpr_0.1pct"]["minority_alert_recall"] for r in recs]),
                "minority_fine_recall": _agg_mean_std([r["fpr_0.1pct"]["minority_fine_recall"] for r in recs]),
                "caa_ER_all": _agg_mean_std([r["fpr_0.1pct"]["caa"]["ER_all"] for r in recs]),
                "caa_ER_cond": _agg_mean_std([r["fpr_0.1pct"]["caa"]["ER_conditional"] for r in recs]),
                "cpgd_sub_ER_all": _agg_mean_std([r["fpr_0.1pct"]["cpgd_sub"]["ER_all"] for r in recs]),
                "cpgd_sub_ER_cond": _agg_mean_std([r["fpr_0.1pct"]["cpgd_sub"]["ER_conditional"] for r in recs]),
                "union_ER_all": _agg_mean_std([r["fpr_0.1pct"]["union"]["ER_all"] for r in recs]),
                "union_ER_cond": _agg_mean_std([r["fpr_0.1pct"]["union"]["ER_conditional"] for r in recs]),
                "moeva2_ER_all": _agg_mean_std([r["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for r in recs]),
            },
        }
        assert ab_variants[vname]["fpr_0.1pct"]["union_ER_all"]["mean"] + 1e-12 >= max(
            ab_variants[vname]["fpr_0.1pct"]["caa_ER_all"]["mean"],
            ab_variants[vname]["fpr_0.1pct"]["cpgd_sub_ER_all"]["mean"],
        )
        print(f"[UNSW n=6 {vname:16s}] FPR={ab_variants[vname]['fpr_0.1pct']['test_fpr']['mean']*100:.3f}% MinA={ab_variants[vname]['fpr_0.1pct']['minority_alert_recall']['mean']*100:.2f}% CAA_cond={ab_variants[vname]['fpr_0.1pct']['caa_ER_cond']['mean']*100:.2f}%", flush=True)

    (PROJECT_ROOT / "results" / "logs" / "ablations_unsw_nb15.json").write_text(
        json.dumps({"dataset": "unsw_nb15", "seeds": [42, 43, 44, 45, 46, 47], "variants": ab_variants}, indent=2),
        encoding="utf-8",
    )

    # Refresh main_unsw_nb15_summary.json if protoguard_seed46 was missing earlier (preserving LightGBM-Adv)
    unsw_sum_p = PROJECT_ROOT / "results" / "logs" / "main_unsw_nb15_summary.json"
    if unsw_sum_p.exists():
        unsw_sum = json.loads(unsw_sum_p.read_text(encoding="utf-8"))
        if unsw_sum["methods"]["ProtoGuard"]["n_seeds"] < 5:
            from scripts.run_v06_stage0_reeval import NEURAL_METHODS_MAIN, SLUG_MAP, _enrich_summary_matched_fields
            lgbm_preserved = unsw_sum["methods"].get("LightGBM-Adv")
            recs_all: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in NEURAL_METHODS_MAIN + ["LightGBM-Adv"]}
            unsw_log_dir = PROJECT_ROOT / "results" / "logs" / "main_unsw_nb15"
            for s in (42, 43, 44, 45, 46):
                lp_lgbm = unsw_log_dir / f"lightgbm_adv_seed{s}.json"
                if lp_lgbm.exists():
                    recs_all["LightGBM-Adv"][s] = json.loads(lp_lgbm.read_text(encoding="utf-8"))
                for m in NEURAL_METHODS_MAIN:
                    lp = unsw_log_dir / f"{SLUG_MAP[m]}_seed{s}.json"
                    if lp.exists():
                        recs_all[m][s] = json.loads(lp.read_text(encoding="utf-8"))
            refreshed = _summarize_all(
                dataset="unsw_nb15",
                methods=NEURAL_METHODS_MAIN + ["LightGBM-Adv"],
                seeds=[42, 43, 44, 45, 46],
                records=recs_all,
                caa_sub_n=int(caa_sub_x.shape[0]),
                strat_n=int(strat_x.shape[0]),
            )
            _enrich_summary_matched_fields(refreshed, recs_all, [42, 43, 44, 45, 46])
            if lgbm_preserved is not None:
                refreshed["methods"]["LightGBM-Adv"] = lgbm_preserved
            unsw_sum_p.write_text(json.dumps(refreshed, indent=2), encoding="utf-8")
            print(f"Refreshed {unsw_sum_p} with ProtoGuard n={refreshed['methods']['ProtoGuard']['n_seeds']}", flush=True)

    # 2) Sweep Actual Test FPR in [1e-4, 1e-2] for pAUC & matched-FPR interpolation on UNSW (n=6) + cal-vs-test KS audit
    def _sweep_pauc(models_list: list[tuple[int, torch.nn.Module]], t_ds: ParquetFlowDataset, c_ben: torch.Tensor, s_x: torch.Tensor, s_y: np.ndarray, rep_op: Any, nrm: FixedAffineNorm, b_idx: int, min_cls: list[int], cw_pop: dict[int, int]) -> dict[str, Any]:
        ty = t_ds.y.numpy()
        t_ben = ty == b_idx
        t_mal = ~t_ben
        s_vec = 0.25 * nrm.scale.to(device)
        grid = np.geomspace(1e-4, 1e-2, 25)
        all_pauc_min, all_pauc_dr, all_pauc_er, all_pauc_er_all = [], [], [], []
        interp_010_min, interp_010_dr, interp_010_er, interp_010_er_all = [], [], [], []
        ks_stats: list[dict[str, float]] = []
        trapz_fn = getattr(np, "trapezoid", np.trapz)

        for s, mod in models_list:
            cal_sc = 1.0 - _predict_probs_batched(mod, c_ben, device, eval_bs)[:, b_idx]
            test_probs = _predict_probs_batched(mod, t_ds.x, device, eval_bs)
            test_sc = 1.0 - test_probs[:, b_idx]
            ks = stats.ks_2samp(cal_sc, test_sc[t_ben])
            ks_stats.append({"seed": s, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "cal_q999": float(np.quantile(cal_sc, 0.999)), "test_q999": float(np.quantile(test_sc[t_ben], 0.999))})

            strat_clean = 1.0 - _predict_probs_batched(mod, s_x, device, eval_bs)[:, b_idx]
            cpgd_adv = _multiscale_cpgd(mod, s_x, rep_op, b_idx, s_vec, device, eval_bs, s, steps=30)

            # Sweep test benign quantiles directly to trace exact Actual Test FPR curve
            fpr_pts, min_pts, dr_pts, er_pts, er_all_pts = [], [], [], [], []
            for tfpr in np.geomspace(5e-5, 2e-2, 45):
                tau_t = float(np.quantile(test_sc[t_ben], 1.0 - tfpr))
                actual_fpr = float((test_sc[t_ben] >= tau_t).mean())
                dr = float((test_sc[t_mal] >= tau_t).mean())
                mr = compute_minority_recall(ty, test_probs, tau=tau_t, benign_idx=b_idx, minority_classes=min_cls)
                em = compute_evasion_metrics(s_y, strat_clean, cpgd_adv, tau=tau_t, benign_idx=b_idx, class_weights_pop=cw_pop)
                fpr_pts.append(actual_fpr)
                min_pts.append(float(mr["minority_alert_recall"]))
                dr_pts.append(dr)
                er_pts.append(float(em["ER_conditional"]) if np.isfinite(em["ER_conditional"]) else 1.0)
                er_all_pts.append(float(em["ER_all"]))

            order = np.argsort(fpr_pts)
            fx = np.asarray(fpr_pts)[order]
            mx = np.asarray(min_pts)[order]
            dx = np.asarray(dr_pts)[order]
            ex = np.asarray(er_pts)[order]
            eax = np.asarray(er_all_pts)[order]
            m_grid = np.interp(grid, fx, mx)
            d_grid = np.interp(grid, fx, dx)
            e_grid = np.interp(grid, fx, ex)
            ea_grid = np.interp(grid, fx, eax)
            log_g = np.log10(grid)
            norm_w = float(log_g[-1] - log_g[0])
            all_pauc_min.append(float(trapz_fn(m_grid, log_g) / norm_w))
            all_pauc_dr.append(float(trapz_fn(d_grid, log_g) / norm_w))
            all_pauc_er.append(float(trapz_fn(e_grid, log_g) / norm_w))
            all_pauc_er_all.append(float(trapz_fn(ea_grid, log_g) / norm_w))
            interp_010_min.append(float(np.interp(1e-3, fx, mx)))
            interp_010_dr.append(float(np.interp(1e-3, fx, dx)))
            interp_010_er.append(float(np.interp(1e-3, fx, ex)))
            interp_010_er_all.append(float(np.interp(1e-3, fx, eax)))

        return {
            "pauc_logfpr_1e4_to_1e2_min_alert": _agg_mean_std(all_pauc_min),
            "pauc_logfpr_1e4_to_1e2_dr_clean": _agg_mean_std(all_pauc_dr),
            "pauc_logfpr_1e4_to_1e2_cpgd_er_cond": _agg_mean_std(all_pauc_er),
            "pauc_logfpr_1e4_to_1e2_cpgd_er_all": _agg_mean_std(all_pauc_er_all),
            "matched_actual_fpr_0.1pct_min_alert": _agg_mean_std(interp_010_min),
            "matched_actual_fpr_0.1pct_dr_clean": _agg_mean_std(interp_010_dr),
            "matched_actual_fpr_0.1pct_cpgd_er_cond": _agg_mean_std(interp_010_er),
            "matched_actual_fpr_0.1pct_cpgd_er_all": _agg_mean_std(interp_010_er_all),
            "cal_vs_test_benign_ks_summary": {
                "ks_stat": _agg_mean_std([x["ks_stat"] for x in ks_stats]),
                "ks_p": _agg_mean_std([x["ks_p"] for x in ks_stats]),
            },
            "cal_vs_test_benign_ks_per_seed": ks_stats,
        }

    unsw_pauc = {
        vname: _sweep_pauc(ab_models_for_pauc[vname], test_ds, cal_x_benign, strat_x, strat_y, repair_op, norm, benign_idx, minority_classes, class_weights_pop)
        for vname in ("ProtoGuard_Full", "A1_Bidirectional", "A3_No_Suppress")
    }

    # CIC-IDS2017 matched-FPR pAUC (n=3) + Clopper-Pearson & Cluster CIs for extreme_low_fpr_ablations_cic2017.json
    c_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    c_spec = load_fd_dag(PROJECT_ROOT / c_cfg["dataset"]["fd_dag_config"])
    c_rep = build_repair_operator(c_spec, compile_cuda=True)
    c_meta = json.loads((PROJECT_ROOT / c_cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    c_splits = np.load(PROJECT_ROOT / c_cfg["dataset"]["splits_dir"] / "splits.npz")
    c_pq = PROJECT_ROOT / c_cfg["dataset"]["parquet_path"]
    c_train = ParquetFlowDataset(c_pq, c_spec.feature_names, indices=c_splits["train_idx"])
    c_cal = ParquetFlowDataset(c_pq, c_spec.feature_names, indices=c_splits["cal_idx"])
    c_test = ParquetFlowDataset(c_pq, c_spec.feature_names, indices=c_splits["test_idx"])
    c_strat = ParquetFlowDataset(c_pq, c_spec.feature_names, indices=c_splits["stratified_mal_test_idx"])
    c_norm = FixedAffineNorm.from_data(c_train.x, mode="standard")
    c_ben = int(c_meta["benign_label_id"])
    c_ncls = int(c_meta["num_classes"])
    c_min = [int(x) for x in c_meta["minority_classes"]]
    c_pop = {int(k): int(v) for k, v in c_meta["class_weights_pop"].items()}
    c_tcfg = {**c_cfg["model"], **c_cfg["training"]}
    c_cal_ben = c_cal.x[c_cal.y.numpy() == c_ben]
    c_test_ben_mask = c_test.y.numpy() == c_ben
    c_grp_all = pq.read_table(c_pq, columns=["session_group_id"])["session_group_id"].to_numpy()
    c_test_ben_grp = c_grp_all[c_splits["test_idx"]][c_test_ben_mask]

    cic_models: dict[str, list[tuple[int, torch.nn.Module]]] = {}
    for vname, pat in (
        ("ProtoGuard_Full", PROJECT_ROOT / "results/checkpoints/main_cic2017/protoguard_seed{s}.pt"),
        ("A1_Bidirectional", PROJECT_ROOT / "results/checkpoints/ablations_cic2017/A1_Bidirectional_seed{s}.pt"),
        ("A3_No_Suppress", PROJECT_ROOT / "results/checkpoints/ablations_cic2017/A3_No_Suppress_seed{s}.pt"),
    ):
        cic_models[vname] = []
        for s in (42, 43, 44):
            mod = _build_neural_architecture("ProtoGuard", c_norm, c_spec, c_ncls, c_tcfg).to(device)
            mod.load_state_dict(torch.load(str(pat).format(s=s), map_location=device, weights_only=True))
            cic_models[vname].append((s, mod.eval()))

    cic_pauc = {
        vname: _sweep_pauc(cic_models[vname], c_test, c_cal_ben, c_strat.x, c_strat.y.numpy(), c_rep, c_norm, c_ben, c_min, c_pop)
        for vname in ("ProtoGuard_Full", "A1_Bidirectional", "A3_No_Suppress")
    }

    # Add exact binomial & cluster CI counts to extreme_low_fpr_ablations_cic2017.json
    ex_p = PROJECT_ROOT / "results" / "logs" / "extreme_low_fpr_ablations_cic2017.json"
    if ex_p.exists():
        exd = json.loads(ex_p.read_text(encoding="utf-8"))
        for vname, mod_list in cic_models.items():
            s42, mod42 = mod_list[0]
            cal_sc42 = 1.0 - _predict_probs_batched(mod42, c_cal_ben, device, eval_bs)[:, c_ben]
            test_ben_sc42 = 1.0 - _predict_probs_batched(mod42, c_test.x[c_test_ben_mask], device, eval_bs)[:, c_ben]
            ci_info: dict[str, Any] = {}
            for tag, alpha in (("fpr_0.01pct", 1e-4), ("fpr_0.005pct", 5e-5)):
                tau, cal_fp, cal_nb = calibrate_threshold(cal_sc42, target_fpr=alpha)
                test_fp = int((test_ben_sc42 >= tau).sum())
                test_nb = int(len(test_ben_sc42))
                ci_info[tag] = {
                    "seed": s42,
                    "cal_fp": cal_fp,
                    "cal_nb": cal_nb,
                    "test_fp": test_fp,
                    "test_nb": test_nb,
                    "exact_binomial_ci95": exact_binomial_ci(test_fp, test_nb, 0.95),
                    "cluster_bootstrap_ci95": cluster_bootstrap_fpr_ci(test_ben_sc42, c_test_ben_grp, tau, n_boot=500, seed=42),
                }
            exd["variants"][vname]["seed42_count_and_ci95"] = ci_info
        ex_p.write_text(json.dumps(exd, indent=2), encoding="utf-8")

    # Save matched-FPR pAUC & UNSW val/cal isolation audit
    assert len(set(splits["val_idx"].tolist()) & set(splits["cal_idx"].tolist())) == 0
    pg_t_mean = ab_variants["ProtoGuard_Full"]["train_seconds"]["mean"]
    a1_t_mean = ab_variants["A1_Bidirectional"]["train_seconds"]["mean"]
    audit_payload = {
        "unsw_val_cal_disjoint": True,
        "unsw_val_n": int(len(splits["val_idx"])),
        "unsw_cal_n": int(len(splits["cal_idx"])),
        "unsw_train_time_ratio_pg_over_a1": float(pg_t_mean / max(a1_t_mean, 1e-6)),
        "unsw_n6_matched_fpr_pauc": unsw_pauc,
        "cic2017_n3_matched_fpr_pauc": cic_pauc,
    }
    out_p = PROJECT_ROOT / "results" / "logs" / "matched_fpr_pauc_audit.json"
    out_p.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    print(f"Saved matched-FPR pAUC audit to {out_p}", flush=True)


def run_independent_holdout(device: torch.device, n_jobs: int = 4) -> None:
    """Task 1.3: Single locked forward evaluation on an untouched session-disjoint CIC-IDS2017 holdout set."""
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

    # Build untouched session-disjoint holdout from test_idx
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
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    hold_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=hold_all)
    hold_mal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=hold_mal)
    norm = FixedAffineNorm.from_data(train_ds.x, mode="standard")
    tcfg = {**cfg["model"], **cfg["training"]}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    cal_ben = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    hold_y = hold_ds.y.numpy()
    hold_mal_x = hold_mal_ds.x
    hold_mal_y = hold_mal_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_sub_idx = _select_caa_subset(hold_mal_x, hold_mal_y, max_per_class=20, seed=7777)
    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    step_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "main_cic2017"
    slug_map = {"TRADES": "trades", "CPGD-AT": "cpgd_at", "Feature-Masking": "feature_masking", "LightGBM-Adv": "lightgbm_adv", "ProtoGuard": "protoguard"}

    methods_res: dict[str, Any] = {}
    for m in ("TRADES", "CPGD-AT", "Feature-Masking", "LightGBM-Adv", "ProtoGuard"):
        slug = slug_map[m]
        recs: list[dict[str, float]] = []
        for s in (42, 43, 44, 45, 46):
            tau = float(json.loads((log_dir / f"{slug}_seed{s}.json").read_text(encoding="utf-8"))["tau_0.1pct"])
            if m == "LightGBM-Adv":
                mod: Any = LightGBMAdvClassifier.load(ckpt_dir / f"{slug}_seed{s}.joblib")
            else:
                mod = _build_neural_architecture(m, norm, spec, num_classes, tcfg).to(device)
                mod.load_state_dict(torch.load(ckpt_dir / f"{slug}_seed{s}.pt", map_location=device, weights_only=True))
                mod.eval()

            probs = _predict_probs_batched(mod, hold_ds.x, device, eval_bs)
            sc_all = 1.0 - probs[:, benign_idx]
            fpr_h = float((sc_all[hold_y == benign_idx] >= tau).mean())
            dr_h = float((sc_all[hold_y != benign_idx] >= tau).mean())
            f1_h = float(f1_score(hold_y, np.argmax(probs, axis=1), average="macro"))
            mr_h = compute_minority_recall(hold_y, probs, tau=tau, benign_idx=benign_idx, minority_classes=minority_classes)

            clean_sub = 1.0 - _predict_probs_batched(mod, caa_sub_x, device, eval_bs)[:, benign_idx]
            if m == "LightGBM-Adv":
                x_wb, _ = TreeThresholdConstrainedAttack(mod, cpu_rep, spec, benign_idx=benign_idx, max_rounds=10, seed=s).attack(caa_sub_x.numpy())
                wb_sc = 1.0 - mod.predict_proba(x_wb)[:, benign_idx]
                x_mov, _ = run_moeva2_attack(mod, caa_sub_x.numpy(), cpu_rep, spec, benign_idx=benign_idx, tau=tau, x_ref=x_ref_np, n_gen=10, n_pop=20, n_offsprings=20, n_jobs=n_jobs, seed=s)
                mov_sc = 1.0 - mod.predict_proba(x_mov)[:, benign_idx]
                un_m = compute_union_evasion(caa_sub_y, clean_sub, {"wb": wb_sc, "mov": mov_sc}, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                wb_m = compute_evasion_metrics(caa_sub_y, clean_sub, wb_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                cpgd_er_c, wb_er_c = float(wb_m["ER_conditional"]), float(wb_m["ER_conditional"])
            else:
                from scripts.run_v06_stage0_reeval import _reeval_single_model
                cpgd_sc = _multiscale_cpgd(mod, caa_sub_x, repair_op, benign_idx, step_vec, device, eval_bs, s, steps=30)
                from src.attacks.tb_adapter import run_caa_attack
                x_caa, _ = run_caa_attack(mod, caa_sub_x, cpu_rep, spec, benign_idx=benign_idx, tau=tau, x_ref=x_ref_np, eps=1.0, steps=30, n_restarts=3, n_gen=10, n_offsprings=20, n_jobs=n_jobs, seed=s)
                caa_sc = 1.0 - _predict_probs_batched(mod, torch.from_numpy(x_caa), device, eval_bs)[:, benign_idx]
                un_m = compute_union_evasion(caa_sub_y, clean_sub, {"caa": caa_sc, "cpgd": cpgd_sc}, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                wb_m = compute_evasion_metrics(caa_sub_y, clean_sub, caa_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                cpgd_m = compute_evasion_metrics(caa_sub_y, clean_sub, cpgd_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                wb_er_c, cpgd_er_c = float(wb_m["ER_conditional"]), float(cpgd_m["ER_conditional"])

            recs.append({
                "clean_macro_f1": f1_h, "test_fpr": fpr_h, "DR_clean": dr_h,
                "minority_alert_recall": float(mr_h["minority_alert_recall"]),
                "minority_fine_recall": float(mr_h["minority_fine_recall"]),
                "wb_or_caa_er_cond": wb_er_c, "cpgd_er_cond": cpgd_er_c, "union_er_cond": float(un_m["ER_conditional"]),
                "union_er_all": float(un_m["ER_all"]),
            })

        methods_res[m] = {k: _agg_mean_std([r[k] for r in recs]) for k in recs[0]}
        print(
            f"[Holdout {m:15s}] F1={methods_res[m]['clean_macro_f1']['mean']:.4f} "
            f"FPR={methods_res[m]['test_fpr']['mean']*100:.3f}% MinF={methods_res[m]['minority_fine_recall']['mean']*100:.2f}% "
            f"Union_cond={methods_res[m]['union_er_cond']['mean']*100:.2f}%",
            flush=True,
        )

    out_p = PROJECT_ROOT / "results" / "logs" / "independent_holdout_verification.json"
    out_p.write_text(
        json.dumps(
            {
                "dataset": "cic2017_session_disjoint_holdout",
                "n_holdout_benign": int(len(hold_ben)),
                "n_holdout_mal": int(len(hold_mal)),
                "n_holdout_caa_sub": int(len(caa_sub_y)),
                "zero_session_overlap_with_strat_and_tier1": True,
                "methods": methods_res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved independent holdout results to {out_p}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1 v0.6 optimizations.")
    parser.add_argument("--step", choices=["lgbm-wb", "matched-fpr", "holdout", "all"], required=True)
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    device = configure_runtime(max_threads=8)
    if args.step in ("matched-fpr", "all"):
        run_matched_fpr_and_unsw_n6(device, n_jobs=args.n_jobs)
    if args.step in ("lgbm-wb", "all"):
        run_lgbm_wb_and_cost(device, n_jobs=args.n_jobs)
    if args.step in ("holdout", "all"):
        run_independent_holdout(device, n_jobs=args.n_jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
