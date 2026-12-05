"""Stage 4 (v0.6): CIC-IoT-2023 (32 window-invariant features) generalization benchmark (6 methods x 3 seeds)."""

from __future__ import annotations

import argparse
import json
import sys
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
    _summarize_all,
    _train_method,
)
from scripts.run_v06_stage0_reeval import _enrich_summary_matched_fields, _export_per_sample, _reeval_single_model
from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_moeva2_attack
from src.attacks.tree_attack import TreeThresholdConstrainedAttack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import (
    calibrate_threshold,
    calibrate_threshold_for_target_dr,
    cluster_bootstrap_fpr_ci,
    exact_binomial_ci,
)
from src.eval.latency import benchmark_cpu_batch_throughput, benchmark_cpu_single_flow, count_model_size
from src.eval.metrics import compute_evasion_metrics, compute_minority_recall, compute_union_evasion
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime

METHODS = ["Undefended", "TRADES", "CPGD-AT", "Feature-Masking", "ProtoGuard", "LightGBM-Adv"]
SLUG_MAP = {
    "Undefended": "undefended",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "Feature-Masking": "feature_masking",
    "LightGBM-Adv": "lightgbm_adv",
    "ProtoGuard": "protoguard",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CIC-IoT-2023 generalization benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "ciciot2023.yaml").read_text(encoding="utf-8"))
    rt_cfg = cfg.get("runtime", {})
    device = configure_runtime(max_threads=int(rt_cfg.get("max_threads", 8)))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)

    splits_dir = PROJECT_ROOT / cfg["dataset"]["splits_dir"]
    meta = json.loads((splits_dir / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(splits_dir / "splits.npz")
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
    tcfg = {**cfg["model"], **cfg["training"]}
    batch_size = int(rt_cfg.get("train_batch_size", 1024))
    num_workers = int(rt_cfg.get("num_workers", 4))
    eval_bs = int(rt_cfg.get("eval_batch_size", 4096))

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    test_y_np = test_ds.y.numpy()
    test_g_np = pq.read_table(pq_path, columns=["session_group_id"])["session_group_id"].to_numpy()[splits["test_idx"]]
    test_b_mask = test_y_np == benign_idx
    test_b_groups = test_g_np[test_b_mask]

    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    caa_sub_np = caa_sub_x.numpy()
    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    step_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_ciciot2023"
    log_dir = PROJECT_ROOT / "results" / "logs" / "main_ciciot2023"
    ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / "ciciot2023"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    records: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in METHODS}

    for s in args.seeds:
        for m in METHODS:
            slug = SLUG_MAP[m]
            log_p = log_dir / f"{slug}_seed{s}.json"
            is_tree = m == "LightGBM-Adv"
            ckpt_p = ckpt_dir / f"{slug}_seed{s}.{'joblib' if is_tree else 'pt'}"

            if ckpt_p.exists() and log_p.exists():
                rec = json.loads(log_p.read_text(encoding="utf-8"))
                records[m][s] = rec
                print(f"[CIC-IoT-2023 RESUME] {m} s={s}", flush=True)
                continue

            mod, tr_s = _train_method(
                method_name=m, train_ds=train_ds, norm=norm, spec=spec, repair_op=repair_op,
                num_classes=num_classes, benign_idx=benign_idx, class_counts=class_counts,
                train_cfg=tcfg, device=device, batch_size=batch_size, num_workers=num_workers,
                max_threads=int(rt_cfg.get("max_threads", 8)), seed=s,
            )
            if is_tree:
                mod.save(ckpt_p)
            else:
                torch.save(mod.state_dict(), ckpt_p)
                mod.eval()

            cal_sc = 1.0 - _predict_probs_batched(mod, cal_x_benign, device, eval_bs)[:, benign_idx]
            tau_001, cal_fp_001, n_b_cal = calibrate_threshold(cal_sc, target_fpr=0.001)
            tau_010, cal_fp_010, _ = calibrate_threshold(cal_sc, target_fpr=0.01)

            test_probs = _predict_probs_batched(mod, test_ds.x, device, eval_bs)
            test_sc = 1.0 - test_probs[:, benign_idx]
            test_b_sc = test_sc[test_b_mask]
            clean_macro_f1 = float(f1_score(test_y_np, np.argmax(test_probs, axis=1), average="macro"))

            fpr_ci_001 = exact_binomial_ci(int((test_b_sc >= tau_001).sum()), len(test_b_sc), 0.95)
            cluster_ci_001 = cluster_bootstrap_fpr_ci(test_b_sc, test_b_groups, tau_001, n_boot=300, seed=s)
            clean_001 = compute_evasion_metrics(test_y_np, test_sc, test_sc, tau=tau_001, benign_idx=benign_idx)
            min_001 = compute_minority_recall(test_y_np, test_probs, tau=tau_001, benign_idx=benign_idx, minority_classes=minority_classes)

            fpr_ci_010 = exact_binomial_ci(int((test_b_sc >= tau_010).sum()), len(test_b_sc), 0.95)
            clean_010 = compute_evasion_metrics(test_y_np, test_sc, test_sc, tau=tau_010, benign_idx=benign_idx)
            min_010 = compute_minority_recall(test_y_np, test_probs, tau=tau_010, benign_idx=benign_idx, minority_classes=minority_classes)

            tau95, _, _ = calibrate_threshold_for_target_dr(test_sc[test_y_np != benign_idx], target_dr=0.95)
            tau99, _, _ = calibrate_threshold_for_target_dr(test_sc[test_y_np != benign_idx], target_dr=0.99)
            fixed_dr95 = exact_binomial_ci(int((test_b_sc >= tau95).sum()), len(test_b_sc), 0.95)
            fixed_dr99 = exact_binomial_ci(int((test_b_sc >= tau99).sum()), len(test_b_sc), 0.95)

            if not is_tree:
                res_001 = _reeval_single_model(
                    model=mod, spec=spec, repair_op=repair_op, cpu_rep=cpu_rep, norm=norm,
                    strat_x=strat_x, strat_y=strat_y, caa_sub_x=caa_sub_x, caa_sub_y=caa_sub_y,
                    caa_in_strat_idx=caa_in_strat_idx, x_ref_np=x_ref_np, benign_idx=benign_idx,
                    class_weights_pop=class_weights_pop, device=device, eval_bs=eval_bs,
                    step_size_scale=float(tcfg.get("step_size_scale", 0.25)),
                    tau_001=tau_001, seed=s, per_sample_out=ps_dir / f"{slug}_seed{s}.parquet", n_jobs=args.n_jobs,
                )
                fpr001_block = {
                    "test_fpr_ci": fpr_ci_001,
                    "test_cluster_fpr_ci": cluster_ci_001,
                    "DR_clean": clean_001["DR_clean"],
                    "minority_alert_recall": min_001["minority_alert_recall"],
                    "minority_fine_recall": min_001["minority_fine_recall"],
                    **res_001,
                }
            else:
                clean_sub = 1.0 - mod.predict_proba(caa_sub_np)[:, benign_idx]
                x_wb, _ = TreeThresholdConstrainedAttack(mod, cpu_rep, spec, benign_idx=benign_idx, max_passes=3, n_joint_jumps=30, seed=s).attack(caa_sub_np)
                wb_sc = 1.0 - mod.predict_proba(x_wb)[:, benign_idx]
                x_mov, _ = run_moeva2_attack(
                    model=mod, x_mal_phys=caa_sub_np, repair_op=cpu_rep, spec=spec, benign_idx=benign_idx,
                    tau=tau_001, x_ref=x_ref_np, norm="Linf", n_gen=15, n_pop=25, n_offsprings=25, n_jobs=args.n_jobs, seed=s,
                )
                mov_sc = 1.0 - mod.predict_proba(x_mov)[:, benign_idx]
                tr_sc = np.full(len(caa_sub_y), np.inf, dtype=np.float64)
                for surr_m, fname in (("Undefended", f"undefended_seed{s}.pt"), ("ProtoGuard", f"protoguard_seed{s}.pt")):
                    if not (ckpt_dir / fname).exists():
                        continue
                    surr = _build_neural_architecture(surr_m, norm, spec, num_classes, tcfg).to(device)
                    surr.load_state_dict(torch.load(ckpt_dir / fname, map_location=device, weights_only=True))
                    surr.eval()
                    for r_idx, (r_init, s_scale) in enumerate([(True, 0.05), (True, 0.25), (False, 0.02)]):
                        cand_np = DirectionAwareCPGD(
                            surr, repair_op, benign_idx=benign_idx, steps=40, step_size=step_vec, n_restarts=1,
                            objective="margin", random_init=r_init, use_feasible_scale=True, projected_grad=False,
                            step_scale=s_scale, seed=s + r_idx,
                        ).attack(caa_sub_x.to(device)).cpu().numpy()
                        tr_sc = np.minimum(tr_sc, 1.0 - mod.predict_proba(cand_np)[:, benign_idx])

                wb_m = compute_evasion_metrics(caa_sub_y, clean_sub, wb_sc, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                mov_m = compute_evasion_metrics(caa_sub_y, clean_sub, mov_sc, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                tr_m = compute_evasion_metrics(caa_sub_y, clean_sub, tr_sc, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                union_m = compute_union_evasion(caa_sub_y, clean_sub, {"tree_wb": wb_sc, "moeva2": mov_sc, "transfer": tr_sc}, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
                assert union_m["ER_all"] + 1e-12 >= max(wb_m["ER_all"], mov_m["ER_all"])
                assert union_m["ER_conditional"] + 1e-12 >= max(wb_m["ER_conditional"], mov_m["ER_conditional"])
                _export_per_sample(
                    ps_dir / f"{slug}_seed{s}.parquet", sample_ids=caa_in_strat_idx, true_class=caa_sub_y,
                    class_weights_pop=class_weights_pop, clean_score=clean_sub, caa_score=wb_sc,
                    cpgd_score=tr_sc, moeva2_score=mov_sc, tau=tau_001,
                )
                fpr001_block = {
                    "test_fpr_ci": fpr_ci_001,
                    "test_cluster_fpr_ci": cluster_ci_001,
                    "DR_clean": clean_001["DR_clean"],
                    "minority_alert_recall": min_001["minority_alert_recall"],
                    "minority_fine_recall": min_001["minority_fine_recall"],
                    "tree_wb": wb_m,
                    "transfer_sub": tr_m,
                    "moeva2_score_bb": mov_m,
                    "union": union_m,
                }

            rec = {
                "method": m,
                "seed": int(s),
                "train_seconds": float(tr_s),
                "clean_macro_f1": clean_macro_f1,
                "n_b_cal": int(n_b_cal),
                "tau_0.1pct": float(tau_001),
                "cal_fp_0.1pct": int(cal_fp_001),
                "tau_1pct": float(tau_010),
                "cal_fp_1pct": int(cal_fp_010),
                "fixed_dr95_test_fpr": fixed_dr95,
                "fixed_dr99_test_fpr": fixed_dr99,
                "fpr_0.1pct": fpr001_block,
                "fpr_1pct": {
                    "test_fpr_ci": fpr_ci_010,
                    "DR_clean": clean_010["DR_clean"],
                    "minority_alert_recall": min_010["minority_alert_recall"],
                    "minority_fine_recall": min_010["minority_fine_recall"],
                    "cpgd_full": fpr001_block.get("cpgd_full"),
                    "caa": fpr001_block.get("caa"),
                    "union": fpr001_block["union"],
                    "moeva2_score_bb": fpr001_block["moeva2_score_bb"],
                },
            }
            log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            records[m][s] = rec
            if is_tree:
                print(
                    f"[CIC-IoT-2023 {m:15s} s={s}] F1={clean_macro_f1:.4f} DR={clean_001['DR_clean']*100:.2f}% "
                    f"MinA/F={min_001['minority_alert_recall']*100:.1f}/{min_001['minority_fine_recall']*100:.1f}% | "
                    f"TreeWB_cond={wb_m['ER_conditional']*100:.2f}% Union_cond={union_m['ER_conditional']*100:.2f}%",
                    flush=True,
                )
            else:
                print(
                    f"[CIC-IoT-2023 {m:15s} s={s}] F1={clean_macro_f1:.4f} DR={clean_001['DR_clean']*100:.2f}% "
                    f"MinA/F={min_001['minority_alert_recall']*100:.1f}/{min_001['minority_fine_recall']*100:.1f}% | "
                    f"CAA_cond={fpr001_block['caa']['ER_conditional']*100:.2f}% Union_cond={fpr001_block['union']['ER_conditional']*100:.2f}%",
                    flush=True,
                )

    seeds = [int(s) for s in args.seeds]
    summary = _summarize_all(
        dataset="ciciot2023", methods=METHODS, seeds=seeds, records=records,
        caa_sub_n=int(caa_sub_x.shape[0]), strat_n=int(strat_x.shape[0]),
    )
    _enrich_summary_matched_fields(summary, records, seeds)

    # Patch LightGBM-Adv tree_wb / union fields in summary
    lg_recs = [records["LightGBM-Adv"][s] for s in seeds]
    lg_f0 = summary["methods"]["LightGBM-Adv"]["fpr_0.1pct"]
    for sk, (p1, p2) in (
        ("tree_wb_er_all", ("tree_wb", "ER_all")),
        ("tree_wb_er_cond", ("tree_wb", "ER_conditional")),
        ("moeva2_er_cond", ("moeva2_score_bb", "ER_conditional")),
        ("union_er_all", ("union", "ER_all")),
        ("union_er_cond", ("union", "ER_conditional")),
    ):
        vals = [float(r["fpr_0.1pct"][p1][p2]) for r in lg_recs]
        lg_f0[sk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1 if len(vals) > 1 else 0))}
    assert lg_f0["union_er_all"]["mean"] + 1e-12 >= max(lg_f0["tree_wb_er_all"]["mean"], lg_f0["moeva2_er_all"]["mean"])
    assert lg_f0["union_er_cond"]["mean"] + 1e-12 >= max(lg_f0["tree_wb_er_cond"]["mean"], lg_f0["moeva2_er_cond"]["mean"])

    # Same-HW 8-thread CPU throughput benchmark (ProtoGuard vs LightGBM-Adv, seed 42)
    x1_np = test_ds.x[:1].numpy()
    xb_256 = test_ds.x[:256]
    pg_mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg)
    pg_mod.load_state_dict(torch.load(ckpt_dir / "protoguard_seed42.pt", map_location="cpu", weights_only=True))
    lg_mod = LightGBMAdvClassifier.load(ckpt_dir / "lightgbm_adv_seed42.joblib")
    summary["same_hw_cpu_latency_seed42"] = {
        "ProtoGuard": {
            "model_size": count_model_size(pg_mod),
            "cpu_1t_median_ms": benchmark_cpu_single_flow(pg_mod, x1_np, n_warmup=100, n_iters=500)["median_ms"],
            "cpu_8t_b256": benchmark_cpu_batch_throughput(pg_mod, xb_256, n_threads=8, n_warmup=20, n_iters=100),
        },
        "LightGBM-Adv": {
            "model_size": count_model_size(lg_mod),
            "cpu_1t_median_ms": benchmark_cpu_single_flow(lg_mod, x1_np, n_warmup=100, n_iters=500)["median_ms"],
            "cpu_8t_b256": benchmark_cpu_batch_throughput(lg_mod, xb_256, n_threads=8, n_warmup=20, n_iters=100),
        },
    }

    out_sum = PROJECT_ROOT / "results" / "logs" / "main_ciciot2023_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved CIC-IoT-2023 summary to {out_sum}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
