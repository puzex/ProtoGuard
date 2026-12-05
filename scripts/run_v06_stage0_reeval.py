"""Stage 0 (v0.6) zero-retraining re-evaluation of all saved checkpoints with fixed CAA, matched C-PGD/Union, ER_cond, and per-sample Parquet export."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import (
    MaskedNIDSWrapper,
    _build_neural_architecture,
    _predict_probs_batched,
    _select_caa_subset,
    _summarize_all,
)
from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_caa_attack, run_moeva2_attack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import calibrate_threshold
from src.eval.metrics import compute_evasion_metrics, compute_union_evasion
from src.models.backbones import MLP
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime

NEURAL_METHODS_MAIN = [
    "Undefended",
    "DAE",
    "TRADES",
    "CPGD-AT",
    "CFA",
    "Feature-Masking",
    "ProtoGuard",
]
CORE_4 = ["TRADES", "CPGD-AT", "Feature-Masking", "ProtoGuard"]
SLUG_MAP = {
    "Undefended": "undefended",
    "DAE": "dae",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "CFA": "cfa",
    "Feature-Masking": "feature_masking",
    "ProtoGuard": "protoguard",
}


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=ddof))}


def _multiscale_cpgd(
    model: Any,
    x_t: torch.Tensor,
    repair_op: Any,
    benign_idx: int,
    step_size_vec: torch.Tensor,
    device: torch.device,
    eval_bs: int,
    seed: int,
    steps: int = 40,
) -> np.ndarray:
    """4-restart multiscale DirectionAwareCPGD returning per-sample min malicious score."""
    x_dev = x_t.to(device)
    best_sc = np.full(x_t.shape[0], np.inf, dtype=np.float64)
    for r_idx, (r_init, s_scale) in enumerate([(True, 0.01), (True, 0.05), (True, 0.25), (False, 0.02)]):
        cpgd = DirectionAwareCPGD(
            model=model,
            repair_op=repair_op,
            benign_idx=benign_idx,
            steps=steps,
            step_size=step_size_vec,
            n_restarts=1,
            objective="margin",
            random_init=r_init,
            use_feasible_scale=True,
            projected_grad=False,
            step_scale=s_scale,
            seed=seed + r_idx,
        )
        cand = cpgd.attack(x_dev).cpu()
        sc = 1.0 - _predict_probs_batched(model, cand, device, eval_bs)[:, benign_idx]
        best_sc = np.minimum(best_sc, sc)
    return best_sc


def _export_per_sample(
    out_path: Path,
    sample_ids: np.ndarray,
    true_class: np.ndarray,
    class_weights_pop: dict[int, int],
    clean_score: np.ndarray,
    caa_score: np.ndarray,
    cpgd_score: np.ndarray,
    moeva2_score: np.ndarray,
    tau: float,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pop_w = np.array([float(class_weights_pop[int(c)]) for c in true_class], dtype=np.float64)
    clean_det = clean_score >= float(tau)
    caa_ev = caa_score < float(tau)
    cpgd_ev = cpgd_score < float(tau)
    union_ev = caa_ev | cpgd_ev
    tbl = pa.table(
        {
            "sample_id": sample_ids.astype(np.int64),
            "true_class": true_class.astype(np.int64),
            "pop_weight": pop_w,
            "clean_score": clean_score.astype(np.float64),
            "caa_score": caa_score.astype(np.float64),
            "cpgd_score": cpgd_score.astype(np.float64),
            "moeva2_score": moeva2_score.astype(np.float64),
            "tau": np.full(len(sample_ids), float(tau), dtype=np.float64),
            "clean_detected": clean_det,
            "caa_evaded": caa_ev,
            "cpgd_evaded": cpgd_ev,
            "union_evaded": union_ev,
        }
    )
    pq.write_table(tbl, out_path)


def _reeval_single_model(
    model: Any,
    spec: Any,
    repair_op: Any,
    cpu_rep: Any,
    norm: FixedAffineNorm,
    strat_x: torch.Tensor,
    strat_y: np.ndarray,
    caa_sub_x: torch.Tensor,
    caa_sub_y: np.ndarray,
    caa_in_strat_idx: np.ndarray,
    x_ref_np: np.ndarray,
    benign_idx: int,
    class_weights_pop: dict[int, int],
    device: torch.device,
    eval_bs: int,
    step_size_scale: float,
    tau_001: float,
    seed: int,
    per_sample_out: Path,
    n_jobs: int = 4,
) -> dict[str, Any]:
    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
    strat_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(strat_y)}
    step_vec = float(step_size_scale) * norm.scale.to(device)

    strat_clean_sc = 1.0 - _predict_probs_batched(model, strat_x, device, eval_bs)[:, benign_idx]
    caa_clean_sc = strat_clean_sc[caa_in_strat_idx]

    cpgd_full_sc = _multiscale_cpgd(model, strat_x, repair_op, benign_idx, step_vec, device, eval_bs, seed, steps=40)
    cpgd_sub_sc = cpgd_full_sc[caa_in_strat_idx]

    x_caa_adv, _ = run_caa_attack(
        model=model,
        x_mal_phys=caa_sub_x,
        repair_op=cpu_rep,
        spec=spec,
        benign_idx=benign_idx,
        tau=tau_001,
        x_ref=x_ref_np,
        eps=1.0,
        steps=40,
        n_restarts=4,
        n_gen=15,
        n_offsprings=25,
        n_jobs=n_jobs,
        seed=seed,
    )
    caa_sc = 1.0 - _predict_probs_batched(model, torch.from_numpy(x_caa_adv), device, eval_bs)[:, benign_idx]

    x_mov_adv, _ = run_moeva2_attack(
        model=model,
        x_mal_phys=caa_sub_x,
        repair_op=cpu_rep,
        spec=spec,
        benign_idx=benign_idx,
        tau=tau_001,
        x_ref=x_ref_np,
        norm="Linf",
        n_gen=15,
        n_pop=25,
        n_offsprings=25,
        n_jobs=n_jobs,
        seed=seed,
    )
    mov_sc = 1.0 - _predict_probs_batched(model, torch.from_numpy(x_mov_adv), device, eval_bs)[:, benign_idx]

    cpgd_full_m = compute_evasion_metrics(
        strat_y, strat_clean_sc, cpgd_full_sc, tau=tau_001, benign_idx=benign_idx, class_weights_pop=strat_pop
    )
    cpgd_sub_m = compute_evasion_metrics(
        caa_sub_y, caa_clean_sc, cpgd_sub_sc, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
    )
    caa_m = compute_evasion_metrics(
        caa_sub_y, caa_clean_sc, caa_sc, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
    )
    mov_m = compute_evasion_metrics(
        caa_sub_y, caa_clean_sc, mov_sc, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
    )
    union_m = compute_union_evasion(
        caa_sub_y,
        caa_clean_sc,
        {"caa": caa_sc, "cpgd": cpgd_sub_sc},
        tau=tau_001,
        benign_idx=benign_idx,
        class_weights_pop=caa_sub_pop,
    )
    assert union_m["ER_all"] + 1e-12 >= max(caa_m["ER_all"], cpgd_sub_m["ER_all"])
    assert union_m["ER_conditional"] + 1e-12 >= max(caa_m["ER_conditional"], cpgd_sub_m["ER_conditional"])

    _export_per_sample(
        per_sample_out,
        sample_ids=caa_in_strat_idx,
        true_class=caa_sub_y,
        class_weights_pop=class_weights_pop,
        clean_score=caa_clean_sc,
        caa_score=caa_sc,
        cpgd_score=cpgd_sub_sc,
        moeva2_score=mov_sc,
        tau=tau_001,
    )

    return {
        "cpgd_full": cpgd_full_m,
        "cpgd_sub": cpgd_sub_m,
        "caa": caa_m,
        "union": union_m,
        "moeva2_score_bb": mov_m,
    }


def _enrich_summary_matched_fields(summary: dict[str, Any], records: dict[str, dict[int, dict[str, Any]]], seeds: list[int]) -> None:
    """Ensure summary carries matched cpgd_sub and ER_conditional fields + hard Union assertion."""
    for m, md in summary["methods"].items():
        if m == "LightGBM-Adv":
            continue
        recs = [records[m][s] for s in seeds if s in records.get(m, {})]
        if not recs:
            continue
        f0 = md["fpr_0.1pct"]
        for key, path_k in (
            ("cpgd_sub_er_all", ("cpgd_sub", "ER_all")),
            ("cpgd_sub_er_cond", ("cpgd_sub", "ER_conditional")),
            ("cpgd_sub_er_cond_micro_pop", ("cpgd_sub", "ER_conditional_micro_pop")),
            ("caa_er_cond", ("caa", "ER_conditional")),
            ("caa_er_cond_micro_pop", ("caa", "ER_conditional_micro_pop")),
            ("caa_er_cond_macro_pop", ("caa", "ER_conditional_macro_pop")),
            ("union_er_cond", ("union", "ER_conditional")),
            ("union_er_cond_micro_pop", ("union", "ER_conditional_micro_pop")),
            ("moeva2_er_cond", ("moeva2_score_bb", "ER_conditional")),
            ("moeva2_er_cond_micro_pop", ("moeva2_score_bb", "ER_conditional_micro_pop")),
        ):
            f0[key] = _mean_std([float(r["fpr_0.1pct"][path_k[0]][path_k[1]]) for r in recs])

        # Hard assertion on summary means
        assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]), (
            f"Summary Union ER_all violation for {m}"
        )
        assert f0["union_er_cond"]["mean"] + 1e-12 >= max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]), (
            f"Summary Union ER_cond violation for {m}"
        )


def reeval_dataset_main(dataset: str, device: torch.device, n_jobs: int = 4) -> None:
    cfg_path = PROJECT_ROOT / "configs" / f"{dataset}.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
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
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    test_y = test_ds.y.numpy()

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / f"main_{dataset}"
    log_dir = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}"
    ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / dataset

    seeds_all = [42, 43, 44, 45, 46, 47, 48, 49] if dataset == "cic2017" else [42, 43, 44, 45, 46]
    records: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in NEURAL_METHODS_MAIN + ["LightGBM-Adv"]}

    for s in seeds_all:
        # Preserve existing LightGBM-Adv logs for seeds 42..46
        lgbm_log = log_dir / f"lightgbm_adv_seed{s}.json"
        if s <= 46 and lgbm_log.exists():
            records["LightGBM-Adv"][s] = json.loads(lgbm_log.read_text(encoding="utf-8"))

        for m in NEURAL_METHODS_MAIN:
            if s > 46 and m not in CORE_4:
                continue
            slug = SLUG_MAP[m]
            ckpt_p = ckpt_dir / f"{slug}_seed{s}.pt"
            log_p = log_dir / f"{slug}_seed{s}.json"
            if not ckpt_p.exists() or not log_p.exists():
                continue

            rec = json.loads(log_p.read_text(encoding="utf-8"))
            mod = _build_neural_architecture(m, norm, spec, num_classes, tcfg).to(device)
            mod.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
            mod.eval()

            if "default_argmax_macro_f1" not in rec:
                test_probs = _predict_probs_batched(mod, test_ds.x, device, eval_bs)
                rec["default_argmax_macro_f1"] = float(f1_score(test_y, np.argmax(test_probs, axis=1), average="macro"))

            res_001 = _reeval_single_model(
                model=mod,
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
                step_size_scale=float(tcfg.get("step_size_scale", 0.25)),
                tau_001=float(rec["tau_0.1pct"]),
                seed=s,
                per_sample_out=ps_dir / f"{slug}_seed{s}.parquet",
                n_jobs=n_jobs,
            )
            rec["fpr_0.1pct"].update(res_001)
            log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            records[m][s] = rec
            print(
                f"[{dataset} {m:15s} s={s}] CAA_all={res_001['caa']['ER_all']*100:.2f}% (cond={res_001['caa']['ER_conditional']*100:.2f}%) | "
                f"CPGD_sub={res_001['cpgd_sub']['ER_all']*100:.2f}% | Union={res_001['union']['ER_all']*100:.2f}% (cond={res_001['union']['ER_conditional']*100:.2f}%) | "
                f"MoEvA2={res_001['moeva2_score_bb']['ER_all']*100:.2f}%",
                flush=True,
            )

    summary = _summarize_all(
        dataset=dataset,
        methods=NEURAL_METHODS_MAIN + ["LightGBM-Adv"],
        seeds=[42, 43, 44, 45, 46],
        records=records,
        caa_sub_n=int(caa_sub_x.shape[0]),
        strat_n=int(strat_x.shape[0]),
    )
    _enrich_summary_matched_fields(summary, records, [42, 43, 44, 45, 46])
    out_sum = PROJECT_ROOT / "results" / "logs" / f"main_{dataset}_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Updated {out_sum}", flush=True)


def reeval_mlp_and_ablations(device: torch.device, n_jobs: int = 4, skip_existing: bool = False) -> None:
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
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

    # 1) MLP secondary backbone
    mlp_sum_p = PROJECT_ROOT / "results" / "logs" / "mlp_cic2017_summary.json"
    mlp_sum = json.loads(mlp_sum_p.read_text(encoding="utf-8"))
    for m in CORE_4:
        slug = SLUG_MAP[m]
        recs_m: list[dict[str, Any]] = []
        for s in (42, 43, 44):
            ckpt_p = PROJECT_ROOT / "results" / "checkpoints" / "mlp_cic2017" / f"{slug}_seed{s}.pt"
            log_p = PROJECT_ROOT / "results" / "logs" / "mlp_cic2017" / f"{slug}_seed{s}.json"
            ps_out = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / "mlp_cic2017" / f"{slug}_seed{s}.parquet"
            rec = json.loads(log_p.read_text(encoding="utf-8"))
            if not (skip_existing and ps_out.exists() and "cpgd_sub" in rec.get("fpr_0.1pct", {})):
                base_mlp = MLP(norm=norm, in_dim=len(spec.feature_names), num_classes=num_classes, hidden_dims=(256, 256, 128), dropout=0.15)
                if m == "Feature-Masking":
                    keep = torch.zeros(len(spec.feature_names), dtype=torch.float32)
                    keep[spec.feature_masking_keep_indices()] = 1.0
                    mod: torch.nn.Module = MaskedNIDSWrapper(base_mlp, keep).to(device)
                else:
                    mod = base_mlp.to(device)
                mod.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
                mod.eval()
                res = _reeval_single_model(
                    mod, spec, repair_op, cpu_rep, norm, strat_x, strat_y, caa_sub_x, caa_sub_y, caa_in_strat_idx,
                    x_ref_np, benign_idx, class_weights_pop, device, eval_bs, float(tcfg.get("step_size_scale", 0.25)),
                    float(rec["tau_0.1pct"]), s, ps_out, n_jobs=n_jobs
                )
                rec["fpr_0.1pct"].update(res)
                log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            recs_m.append(rec)
        f0 = mlp_sum["methods"][m]["fpr_0.1pct"]
        for sk, (p1, p2) in (
            ("caa_er_all", ("caa", "ER_all")),
            ("caa_er_cond", ("caa", "ER_conditional")),
            ("cpgd_sub_er_all", ("cpgd_sub", "ER_all")),
            ("cpgd_sub_er_cond", ("cpgd_sub", "ER_conditional")),
            ("cpgd_full_er_all", ("cpgd_full", "ER_all")),
            ("union_er_all", ("union", "ER_all")),
            ("union_er_cond", ("union", "ER_conditional")),
            ("moeva2_er_all", ("moeva2_score_bb", "ER_all")),
            ("moeva2_er_cond", ("moeva2_score_bb", "ER_conditional")),
        ):
            f0[sk] = _mean_std([float(r["fpr_0.1pct"][p1][p2]) for r in recs_m])
        assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"])
        print(f"[MLP {m:15s}] CAA={f0['caa_er_all']['mean']*100:.2f}% CPGD_sub={f0['cpgd_sub_er_all']['mean']*100:.2f}% Union={f0['union_er_all']['mean']*100:.2f}%", flush=True)
    mlp_sum_p.write_text(json.dumps(mlp_sum, indent=2), encoding="utf-8")

    # 2) CIC-IDS2017 Ablations (note A6/A6b mask Dst Port in forward pass)
    abl_p = PROJECT_ROOT / "results" / "logs" / "ablations_cic2017_summary.json"
    abl = json.loads(abl_p.read_text(encoding="utf-8"))
    dst_idx = spec.index("Dst Port")
    abl_variants = [
        ("A5_Unconstrained_Inner", False),
        ("A6_No_DstPort_ProtoGuard", True),
        ("A6b_No_DstPort_FeatureMasking", True),
        ("A3_No_Suppress", False),
        ("A4_Hinge_Suppress", False),
        ("A2_AllClass_Weights", False),
        ("A1_Bidirectional", False),
    ]
    for vname, mask_dst in abl_variants:
        recs_v: list[dict[str, Any]] = []
        for s in (42, 43, 44):
            ckpt_p = PROJECT_ROOT / "results" / "checkpoints" / "ablations_cic2017" / f"{vname}_seed{s}.pt"
            log_p = PROJECT_ROOT / "results" / "logs" / "ablations_cic2017" / f"{vname}_seed{s}.json"
            ps_out = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / "ablations_cic2017" / f"{vname}_seed{s}.parquet"
            rec = json.loads(log_p.read_text(encoding="utf-8"))
            if not (skip_existing and ps_out.exists() and "cpgd_sub" in rec.get("fpr_0.1pct", {})):
                base_mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg).to(device)
                if vname == "A6_No_DstPort_ProtoGuard":
                    keep = torch.ones(len(spec.feature_names), dtype=torch.float32)
                    keep[dst_idx] = 0.0
                    mod: torch.nn.Module = MaskedNIDSWrapper(base_mod, keep).to(device)
                elif vname == "A6b_No_DstPort_FeatureMasking":
                    keep = torch.zeros(len(spec.feature_names), dtype=torch.float32)
                    keep[[i for i in spec.feature_masking_keep_indices() if i != dst_idx]] = 1.0
                    mod = MaskedNIDSWrapper(base_mod, keep).to(device)
                else:
                    mod = base_mod
                mod.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
                mod.eval()
                res = _reeval_single_model(
                    mod, spec, repair_op, cpu_rep, norm, strat_x, strat_y, caa_sub_x, caa_sub_y, caa_in_strat_idx,
                    x_ref_np, benign_idx, class_weights_pop, device, eval_bs, float(tcfg.get("step_size_scale", 0.25)),
                    float(rec["tau_0.1pct"]), s, ps_out, n_jobs=n_jobs
                )
                rec["fpr_0.1pct"].update(res)
                log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            recs_v.append(rec)
        f0 = abl["variants"][vname]["fpr_0.1pct"]
        for sk, (p1, p2) in (
            ("caa_ER_all", ("caa", "ER_all")),
            ("caa_ER_cond", ("caa", "ER_conditional")),
            ("cpgd_sub_ER_all", ("cpgd_sub", "ER_all")),
            ("cpgd_sub_ER_cond", ("cpgd_sub", "ER_conditional")),
            ("cpgd_full_ER_all", ("cpgd_full", "ER_all")),
            ("union_ER_all", ("union", "ER_all")),
            ("union_ER_cond", ("union", "ER_conditional")),
            ("moeva2_ER_all", ("moeva2_score_bb", "ER_all")),
            ("moeva2_ER_cond", ("moeva2_score_bb", "ER_conditional")),
        ):
            f0[sk] = _mean_std([float(r["fpr_0.1pct"][p1][p2]) for r in recs_v])
        assert f0["union_ER_all"]["mean"] + 1e-12 >= max(f0["caa_ER_all"]["mean"], f0["cpgd_sub_ER_all"]["mean"])
        print(f"[CIC Abl {vname:26s}] CAA={f0['caa_ER_all']['mean']*100:.2f}% CPGD_sub={f0['cpgd_sub_ER_all']['mean']*100:.2f}% Union={f0['union_ER_all']['mean']*100:.2f}%", flush=True)

    # Also update ablations references (ProtoGuard_Full & Feature_Masking_Full from main_cic2017 seeds 42..44)
    for ref_k, slug in (("ProtoGuard_Full", "protoguard"), ("Feature_Masking_Full", "feature_masking")):
        recs_r = [json.loads((PROJECT_ROOT / "results" / "logs" / "main_cic2017" / f"{slug}_seed{s}.json").read_text(encoding="utf-8")) for s in (42, 43, 44)]
        f0 = abl["references"][ref_k]["fpr_0.1pct"]
        for sk, (p1, p2) in (
            ("caa_ER_all", ("caa", "ER_all")),
            ("caa_ER_cond", ("caa", "ER_conditional")),
            ("cpgd_sub_ER_all", ("cpgd_sub", "ER_all")),
            ("cpgd_sub_ER_cond", ("cpgd_sub", "ER_conditional")),
            ("cpgd_full_ER_all", ("cpgd_full", "ER_all")),
            ("union_ER_all", ("union", "ER_all")),
            ("union_ER_cond", ("union", "ER_conditional")),
            ("moeva2_ER_all", ("moeva2_score_bb", "ER_all")),
            ("moeva2_ER_cond", ("moeva2_score_bb", "ER_conditional")),
        ):
            f0[sk] = _mean_std([float(r["fpr_0.1pct"][p1][p2]) for r in recs_r])
        assert f0["union_ER_all"]["mean"] + 1e-12 >= max(f0["caa_ER_all"]["mean"], f0["cpgd_sub_ER_all"]["mean"])

    abl_p.write_text(json.dumps(abl, indent=2), encoding="utf-8")
    print(f"Updated {abl_p}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 0 v0.6 re-evaluation.")
    parser.add_argument("--target", choices=["cic2017", "unsw_nb15", "mlp_abl", "all"], default="all")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    device = configure_runtime(max_threads=8)
    if args.target in ("cic2017", "all"):
        reeval_dataset_main("cic2017", device, n_jobs=args.n_jobs)
    if args.target in ("unsw_nb15", "all"):
        reeval_dataset_main("unsw_nb15", device, n_jobs=args.n_jobs)
    if args.target in ("mlp_abl", "all"):
        reeval_mlp_and_ablations(device, n_jobs=args.n_jobs, skip_existing=bool(args.skip_existing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
