"""P1 Optimizations: Extreme low-FPR ablations, UNSW-NB15 val-tuning & ablations, and LightGBM-Adv cost curve."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import f1_score

from scripts.run_main_benchmark import (
    _build_neural_architecture,
    _evaluate_model,
    _predict_probs_batched,
    _select_caa_subset,
)
from scripts.run_problem_space_and_cost import _compute_cost_stats
from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_moeva2_attack
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.eval.calibration import calibrate_threshold
from src.eval.metrics import compute_evasion_metrics, compute_minority_recall
from src.losses.ac_trades import ac_trades_loss, compute_beta_weights, compute_class_weights
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed


def _agg_mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def run_extreme_fpr_ablations(device: torch.device) -> None:
    """Step P1-A: Evaluate CIC-IDS2017 ablation checkpoints at 0.01% and 0.005% FPR."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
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
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg["model"], **cfg["training"]}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    cal_ben = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    test_y = test_ds.y.numpy()
    test_ben = test_y == benign_idx
    test_mal = ~test_ben
    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    strat_dev = strat_x.to(device)
    step_size_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    variants = [
        ("ProtoGuard_Full", PROJECT_ROOT / "results/checkpoints/main_cic2017/protoguard_seed{s}.pt"),
        ("A1_Bidirectional", PROJECT_ROOT / "results/checkpoints/ablations_cic2017/A1_Bidirectional_seed{s}.pt"),
        ("A3_No_Suppress", PROJECT_ROOT / "results/checkpoints/ablations_cic2017/A3_No_Suppress_seed{s}.pt"),
        ("A4_Hinge_Suppress", PROJECT_ROOT / "results/checkpoints/ablations_cic2017/A4_Hinge_Suppress_seed{s}.pt"),
        ("CPGD-AT", PROJECT_ROOT / "results/checkpoints/main_cic2017/cpgd_at_seed{s}.pt"),
        ("TRADES", PROJECT_ROOT / "results/checkpoints/main_cic2017/trades_seed{s}.pt"),
    ]

    summary: dict[str, Any] = {}
    for vname, pat in variants:
        per_seed: list[dict[str, Any]] = []
        for s in (42, 43, 44):
            mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg).to(device)
            mod.load_state_dict(torch.load(str(pat).format(s=s), map_location=device, weights_only=True))
            mod.eval()
            cal_sc = 1.0 - _predict_probs_batched(mod, cal_ben, device, eval_bs)[:, benign_idx]
            test_probs = _predict_probs_batched(mod, test_ds.x, device, eval_bs)
            test_sc = 1.0 - test_probs[:, benign_idx]
            strat_clean_sc = 1.0 - _predict_probs_batched(mod, strat_x, device, eval_bs)[:, benign_idx]

            # 3-restart C-PGD on stratified_mal_test_idx
            best_adv_sc = np.full(len(strat_y), np.inf, dtype=np.float64)
            for r_idx, (r_init, s_scale) in enumerate([(True, 0.05), (True, 0.25), (False, 0.02)]):
                cpgd = DirectionAwareCPGD(
                    model=mod,
                    repair_op=repair_op,
                    benign_idx=benign_idx,
                    steps=30,
                    step_size=step_size_vec,
                    n_restarts=1,
                    objective="margin",
                    random_init=r_init,
                    use_feasible_scale=True,
                    projected_grad=False,
                    step_scale=s_scale,
                    seed=s + r_idx,
                )
                cand_cpu = cpgd.attack(strat_dev).cpu()
                sc_cand = 1.0 - _predict_probs_batched(mod, cand_cpu, device, eval_bs)[:, benign_idx]
                best_adv_sc = np.minimum(best_adv_sc, sc_cand)

            seed_rec: dict[str, Any] = {"seed": s}
            for tag, alpha in (("fpr_0.01pct", 1e-4), ("fpr_0.005pct", 5e-5)):
                tau, cal_fp, cal_nb = calibrate_threshold(cal_sc, target_fpr=alpha)
                test_fpr = float((test_sc[test_ben] >= tau).mean())
                dr_clean = float((test_sc[test_mal] >= tau).mean())
                min_a = float(
                    np.mean([float((test_sc[test_y == c] >= tau).mean()) for c in minority_classes if (test_y == c).any()])
                )
                pred_fine = np.argmax(test_probs, axis=1)
                min_f = float(
                    np.mean(
                        [
                            float(((test_sc[test_y == c] >= tau) & (pred_fine[test_y == c] == c)).mean())
                            for c in minority_classes
                            if (test_y == c).any()
                        ]
                    )
                )
                em = compute_evasion_metrics(
                    strat_y, strat_clean_sc, best_adv_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=class_weights_pop
                )
                seed_rec[tag] = {
                    "tau": float(tau),
                    "cal_fp": int(cal_fp),
                    "cal_nb": int(cal_nb),
                    "test_fpr": test_fpr,
                    "DR_clean": dr_clean,
                    "minority_alert_recall": min_a,
                    "minority_fine_recall": min_f,
                    "cpgd_er_all": float(em["ER_all"]),
                }
            per_seed.append(seed_rec)

        agg: dict[str, Any] = {"seeds": [42, 43, 44]}
        for tag in ("fpr_0.01pct", "fpr_0.005pct"):
            agg[tag] = {
                k: _agg_mean_std([r[tag][k] for r in per_seed])
                for k in ("test_fpr", "DR_clean", "minority_alert_recall", "minority_fine_recall", "cpgd_er_all")
            }
        summary[vname] = agg
        f01 = agg["fpr_0.01pct"]
        f005 = agg["fpr_0.005pct"]
        print(
            f"[P1-A {vname:18s}] @0.01%FPR: DR={f01['DR_clean']['mean']*100:.2f}% "
            f"MinA={f01['minority_alert_recall']['mean']*100:.2f}% CPGD={f01['cpgd_er_all']['mean']*100:.2f}% | "
            f"@0.005%FPR: DR={f005['DR_clean']['mean']*100:.2f}% MinA={f005['minority_alert_recall']['mean']*100:.2f}%",
            flush=True,
        )

    out_p = PROJECT_ROOT / "results" / "logs" / "extreme_low_fpr_ablations_cic2017.json"
    out_p.write_text(json.dumps({"dataset": "cic2017", "variants": summary}, indent=2), encoding="utf-8")
    print(f"Saved P1-A results to {out_p}", flush=True)


def _train_unsw_ac_trades(
    train_ds: ParquetFlowDataset,
    norm: FixedAffineNorm,
    spec: FDDAGSpec,
    repair_op: Any,
    num_classes: int,
    benign_idx: int,
    class_counts: np.ndarray,
    train_cfg: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    unidirectional: bool = True,
    suppress_mode: str = "softplus",
    k1: float | None = None,
    k2: float | None = None,
    beta0: float | None = None,
    beta_min: float | None = None,
    beta_max: float | None = None,
    inner_steps: int | None = None,
) -> tuple[nn.Module, float]:
    set_global_seed(seed)
    epochs = int(train_cfg.get("epochs", 15))
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    steps = int(inner_steps if inner_steps is not None else train_cfg.get("inner_steps", 5))
    model = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, train_cfg).to(device)
    loader = create_dataloader(train_ds, batch_size=min(1024, len(train_ds)), shuffle=True, num_workers=4, pin_memory=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    w_conserved = compute_class_weights(class_counts, benign_idx=benign_idx, gamma=float(train_cfg.get("gamma", 0.999)))
    beta_cls = compute_beta_weights(
        class_counts,
        benign_idx=benign_idx,
        beta0=float(beta0 if beta0 is not None else train_cfg.get("beta0", 1.0)),
        eta=float(train_cfg.get("eta", 0.5)),
        beta_min=float(beta_min if beta_min is not None else train_cfg.get("beta_min", 0.5)),
        beta_max=float(beta_max if beta_max is not None else train_cfg.get("beta_max", 4.0)),
    )
    step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)
    eff_k1 = float(k1 if k1 is not None else train_cfg.get("k1", 1.0))
    eff_k2 = float(k2 if k2 is not None else train_cfg.get("k2", 1.0))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = ac_trades_loss(
                model=model,
                x_phys=xb,
                y=yb,
                benign_idx=benign_idx,
                w_class=w_conserved,
                beta_class=beta_cls,
                repair_op=repair_op,
                k1=eff_k1,
                k2=eff_k2,
                steps=steps,
                step_size=step_size_vec,
                unidirectional=unidirectional,
                suppress_mode=suppress_mode,
                use_kl=True,
                use_feasible_scale=True,
            )
            loss.backward()
            optimizer.step()
        scheduler.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), float(time.perf_counter() - t0)


def run_unsw_val_tuning(device: torch.device, apply_best: bool = True) -> None:
    """Step P1-B: Strictly tune UNSW-NB15 ProtoGuard hyperparameters on val_idx + cal_idx (zero test access)."""
    cfg_path = PROJECT_ROOT / "configs" / "unsw_nb15.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    val_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["val_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))

    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_counts = np.bincount(train_ds.y.numpy(), minlength=num_classes)
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg["model"], **cfg["training"]}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    cal_ben = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    val_y = val_ds.y.numpy()
    val_mal_mask = val_y != benign_idx
    val_mal_x, val_mal_y = val_ds.x[val_mal_mask], val_y[val_mal_mask]
    val_strat_x, val_strat_y, _ = _select_caa_subset(val_mal_x, val_mal_y, max_per_class=200, seed=42)
    val_strat_dev = val_strat_x.to(device)
    step_size_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    def _eval_on_val(mod: nn.Module) -> dict[str, float]:
        cal_sc = 1.0 - _predict_probs_batched(mod, cal_ben, device, eval_bs)[:, benign_idx]
        tau, _, _ = calibrate_threshold(cal_sc, target_fpr=1e-3)
        val_probs = _predict_probs_batched(mod, val_ds.x, device, eval_bs)
        val_sc = 1.0 - val_probs[:, benign_idx]
        clean_f1 = float(f1_score(val_y, np.argmax(val_probs, axis=1), average="macro"))
        dr_clean = float((val_sc[val_mal_mask] >= tau).mean())
        mr = compute_minority_recall(
            val_y, val_probs, tau=tau, benign_idx=benign_idx, minority_classes=minority_classes
        )
        sc_clean = 1.0 - _predict_probs_batched(mod, val_strat_x, device, eval_bs)[:, benign_idx]
        cpgd = DirectionAwareCPGD(
            model=mod,
            repair_op=repair_op,
            benign_idx=benign_idx,
            steps=20,
            step_size=step_size_vec,
            n_restarts=1,
            objective="margin",
            random_init=True,
            use_feasible_scale=True,
            projected_grad=False,
            seed=42,
        )
        adv_x = cpgd.attack(val_strat_dev).cpu()
        sc_adv = 1.0 - _predict_probs_batched(mod, adv_x, device, eval_bs)[:, benign_idx]
        em = compute_evasion_metrics(
            val_strat_y, sc_clean, sc_adv, tau=tau, benign_idx=benign_idx, class_weights_pop=class_weights_pop
        )
        sel_score = float(clean_f1 + 0.3 * mr["minority_alert_recall"] - em["ER_all"])
        return {
            "val_clean_macro_f1": clean_f1,
            "val_dr_clean": dr_clean,
            "val_min_alert_recall": float(mr["minority_alert_recall"]),
            "val_min_fine_recall": float(mr["minority_fine_recall"]),
            "val_cpgd_er_all": float(em["ER_all"]),
            "selection_score": sel_score,
        }

    # Reference frozen seed=42 checkpoints on val
    ref_cpgd = _build_neural_architecture("CPGD-AT", norm, spec, num_classes, tcfg).to(device)
    ref_cpgd.load_state_dict(
        torch.load(PROJECT_ROOT / "results/checkpoints/main_unsw_nb15/cpgd_at_seed42.pt", map_location=device, weights_only=True)
    )
    ref_pg_old = _build_neural_architecture("ProtoGuard", norm, spec, num_classes, tcfg).to(device)
    ref_pg_old.load_state_dict(
        torch.load(PROJECT_ROOT / "results/checkpoints/main_unsw_nb15/protoguard_seed42.pt", map_location=device, weights_only=True)
    )
    refs = {
        "CPGD-AT_seed42_ref": _eval_on_val(ref_cpgd.eval()),
        "ProtoGuard_v04_seed42_ref": _eval_on_val(ref_pg_old.eval()),
    }
    print("[P1-B Val Ref] CPGD-AT:", refs["CPGD-AT_seed42_ref"], flush=True)
    print("[P1-B Val Ref] PG_v0.4:", refs["ProtoGuard_v04_seed42_ref"], flush=True)

    candidates = {
        "C1": {"beta0": 1.5, "beta_min": 1.0, "beta_max": 4.0, "inner_steps": 8, "k1": 1.0, "k2": 1.0},
        "C2": {"beta0": 2.0, "beta_min": 1.2, "beta_max": 4.0, "inner_steps": 8, "k1": 1.0, "k2": 1.5},
        "C3": {"beta0": 1.5, "beta_min": 1.0, "beta_max": 3.0, "inner_steps": 10, "k1": 1.5, "k2": 1.0},
    }
    cand_results: dict[str, Any] = {}
    for cname, hp in candidates.items():
        mod, tr_s = _train_unsw_ac_trades(
            train_ds, norm, spec, repair_op, num_classes, benign_idx, class_counts, tcfg, device, seed=42, **hp
        )
        metrics = _eval_on_val(mod)
        cand_results[cname] = {"hparams": hp, "train_seconds": tr_s, "val_metrics": metrics}
        print(f"[P1-B Val {cname}] {hp} -> {metrics}", flush=True)

    # Prefer candidates beating CPGD-AT's val_cpgd_er_all, ranked by selection_score
    cpgd_val_er = refs["CPGD-AT_seed42_ref"]["val_cpgd_er_all"]
    beating = [k for k, v in cand_results.items() if v["val_metrics"]["val_cpgd_er_all"] <= cpgd_val_er]
    pool = beating if beating else list(cand_results.keys())
    best_name = max(pool, key=lambda k: cand_results[k]["val_metrics"]["selection_score"])
    best_hp = cand_results[best_name]["hparams"]

    out_p = PROJECT_ROOT / "results" / "logs" / "unsw_val_tuning.json"
    out_p.write_text(
        json.dumps(
            {
                "dataset": "unsw_nb15",
                "val_eval_note": "Strictly evaluated on val_idx + cal_idx (zero test_idx access).",
                "references": refs,
                "candidates": cand_results,
                "selected_candidate": best_name,
                "selected_hparams": best_hp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[P1-B] Selected {best_name}: {best_hp} (saved to {out_p})", flush=True)

    if apply_best:
        for k, v in best_hp.items():
            cfg["training"][k] = v
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"[P1-B] Updated {cfg_path} training config with {best_name}.", flush=True)


def run_unsw_ablations(device: torch.device) -> None:
    """Step P1-C: Train & evaluate A1_Bidirectional and A3_No_Suppress on UNSW-NB15 (seeds 42..44)."""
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

    def _summarize_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "clean_macro_f1": _agg_mean_std([r["clean_macro_f1"] for r in recs]),
            "fpr_0.1pct": {
                "test_fpr": _agg_mean_std([r["fpr_0.1pct"]["test_fpr_ci"]["fpr"] for r in recs]),
                "DR_clean": _agg_mean_std([r["fpr_0.1pct"]["DR_clean"] for r in recs]),
                "minority_alert_recall": _agg_mean_std([r["fpr_0.1pct"]["minority_alert_recall"] for r in recs]),
                "minority_fine_recall": _agg_mean_std([r["fpr_0.1pct"]["minority_fine_recall"] for r in recs]),
                "caa_ER_all": _agg_mean_std([r["fpr_0.1pct"]["caa"]["ER_all"] for r in recs]),
                "cpgd_full_ER_all": _agg_mean_std([r["fpr_0.1pct"]["cpgd_full"]["ER_all"] for r in recs]),
                "union_ER_all": _agg_mean_std([r["fpr_0.1pct"]["union"]["ER_all"] for r in recs]),
                "moeva2_ER_all": _agg_mean_std([r["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for r in recs]),
            },
        }

    ab_variants: dict[str, Any] = {}
    for vname, kw in (
        ("ProtoGuard_Full", {"unidirectional": True, "suppress_mode": "softplus"}),
        ("A1_Bidirectional", {"unidirectional": False, "suppress_mode": "softplus"}),
        ("A3_No_Suppress", {"unidirectional": True, "suppress_mode": "none", "k2": 0.0}),
    ):
        recs: list[dict[str, Any]] = []
        for s in (42, 43, 44):
            mod, tr_s = _train_unsw_ac_trades(
                train_ds, norm, spec, repair_op, num_classes, benign_idx, class_counts, tcfg, device, seed=s, **kw
            )
            if vname == "ProtoGuard_Full":
                ckpt_p = PROJECT_ROOT / "results" / "checkpoints" / "main_unsw_nb15" / f"protoguard_seed{s}.pt"
                torch.save(mod.state_dict(), ckpt_p)
            rec = _evaluate_model(
                method_name="ProtoGuard" if vname == "ProtoGuard_Full" else vname,
                model=mod,
                train_sec=tr_s,
                spec=spec,
                repair_op=repair_op,
                norm=norm,
                cal_x_benign=cal_x_benign,
                val_x_mal=val_x_mal,
                test_ds=test_ds,
                strat_x=strat_x,
                strat_y=strat_y,
                caa_sub_x=caa_sub_x,
                caa_sub_y=caa_sub_y,
                caa_in_strat_idx=caa_in_strat_idx,
                x_ref_np=x_ref_np,
                benign_idx=benign_idx,
                minority_classes=minority_classes,
                class_weights_pop=class_weights_pop,
                device=device,
                eval_bs=eval_bs,
                step_size_scale=float(tcfg.get("step_size_scale", 0.25)),
                caa_n_jobs=4,
                moeva_n_jobs=4,
                attack_both_fpr=False,
                seed=s,
            )
            if vname == "ProtoGuard_Full":
                log_p = PROJECT_ROOT / "results" / "logs" / "main_unsw_nb15" / f"protoguard_seed{s}.json"
                log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            recs.append(rec)
            f0 = rec["fpr_0.1pct"]
            print(
                f"[UNSW Abl {vname} seed={s}] F1={rec['clean_macro_f1']:.4f} "
                f"MinA/F={f0['minority_alert_recall']:.4f}/{f0['minority_fine_recall']:.4f} "
                f"CAA={f0['caa']['ER_all']:.4f} CPGD={f0['cpgd_full']['ER_all']:.4f} Union={f0['union']['ER_all']:.4f}",
                flush=True,
            )
        ab_variants[vname] = _summarize_records(recs)

    out_p = PROJECT_ROOT / "results" / "logs" / "ablations_unsw_nb15.json"
    out_p.write_text(json.dumps({"dataset": "unsw_nb15", "seeds": [42, 43, 44], "variants": ab_variants}, indent=2), encoding="utf-8")
    print(f"Saved P1-C UNSW ablations to {out_p}", flush=True)


def run_lgbm_cost_curve(device: torch.device) -> None:
    """Step P1-D: Evaluate LightGBM-Adv (Score-BB MoEvA2 + Transfer) across all 6 cost scales on CIC-IDS2017."""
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
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    lgbm = LightGBMAdvClassifier.load(PROJECT_ROOT / "results/checkpoints/main_cic2017/lightgbm_adv_seed42.joblib")
    tau = float(json.loads((PROJECT_ROOT / "results/logs/main_cic2017/lightgbm_adv_seed42.json").read_text(encoding="utf-8"))["tau_0.1pct"])

    surrogates: list[nn.Module] = []
    for m_name, fname in (("Undefended", "undefended_seed42.pt"), ("ProtoGuard", "protoguard_seed42.pt")):
        mod = _build_neural_architecture(m_name, norm, spec, num_classes, tcfg).to(device)
        mod.load_state_dict(torch.load(PROJECT_ROOT / "results/checkpoints/main_cic2017" / fname, map_location=device, weights_only=True))
        surrogates.append(mod.eval())

    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    sub_x, sub_y, _ = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    sub_np = sub_x.numpy()
    sub_dev = sub_x.to(device)
    sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(sub_y)}
    dos_ids = {
        int(meta["label_map"][lbl])
        for lbl in ("DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS Slowloris")
        if lbl in meta["label_map"]
    }
    dos_mask = np.isin(sub_y, list(dos_ids))
    dos_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(sub_y[dos_mask])}

    clean_scores = 1.0 - lgbm.predict_proba(sub_np)[:, benign_idx]
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    step_size_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    budget_scales = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    curves: list[dict[str, Any]] = []
    first_50_all: float | str = "not_reached_in_tested_range"
    first_50_dos: float | str = "not_reached_in_tested_range"

    for scale in budget_scales:
        if scale == 0.0:
            best_adv_np = sub_np
            best_scores = clean_scores
        else:
            bcfg = {bk: bv * float(scale) for bk, bv in repair_op.default_budget.items()}
            best_scores = clean_scores.copy()
            best_adv_np = sub_np.copy()

            # 1) Score-BB MoEvA2 under scaled budget
            x_bb, _ = run_moeva2_attack(
                model=lgbm,
                x_mal_phys=sub_np,
                repair_op=cpu_rep,
                spec=spec,
                benign_idx=benign_idx,
                tau=tau,
                x_ref=x_ref_np,
                budget_cfg=bcfg,
                n_gen=10,
                n_pop=20,
                n_offsprings=20,
                n_jobs=4,
                seed=42,
            )
            sc_bb = 1.0 - lgbm.predict_proba(x_bb)[:, benign_idx]
            better_bb = sc_bb < best_scores
            if better_bb.any():
                best_scores = np.where(better_bb, sc_bb, best_scores)
                best_adv_np[better_bb] = x_bb[better_bb]

            # 2) Cross-architecture C-PGD transfer from Undefended & ProtoGuard
            for s_idx, surr in enumerate(surrogates):
                for r_idx, (r_init, s_scale) in enumerate([(True, 0.05), (True, 0.25), (True, 1.0)]):
                    cpgd = DirectionAwareCPGD(
                        model=surr,
                        repair_op=repair_op,
                        benign_idx=benign_idx,
                        budget_cfg=bcfg,
                        steps=30,
                        step_size=step_size_vec,
                        n_restarts=1,
                        objective="margin",
                        random_init=r_init,
                        use_feasible_scale=True,
                        projected_grad=False,
                        step_scale=s_scale,
                        seed=42 + 10 * s_idx + r_idx,
                    )
                    cand_np = cpgd.attack(sub_dev).cpu().numpy()
                    sc_tr = 1.0 - lgbm.predict_proba(cand_np)[:, benign_idx]
                    better_tr = sc_tr < best_scores
                    if better_tr.any():
                        best_scores = np.where(better_tr, sc_tr, best_scores)
                        best_adv_np[better_tr] = cand_np[better_tr]

        em_all = compute_evasion_metrics(sub_y, clean_scores, best_scores, tau=tau, benign_idx=benign_idx, class_weights_pop=sub_pop)
        em_dos = compute_evasion_metrics(
            sub_y[dos_mask], clean_scores[dos_mask], best_scores[dos_mask], tau=tau, benign_idx=benign_idx, class_weights_pop=dos_pop
        )
        c_stats = _compute_cost_stats(sub_np, best_adv_np, spec)
        if first_50_all == "not_reached_in_tested_range" and em_all["ER_all"] >= 0.5:
            first_50_all = float(scale)
        if first_50_dos == "not_reached_in_tested_range" and em_dos["ER_all"] >= 0.5:
            first_50_dos = float(scale)
        curves.append(
            {
                "budget_scale": float(scale),
                "ER_all": float(em_all["ER_all"]),
                "ER_all_micro_pop": float(em_all["ER_all_micro_pop"]),
                "ER_dos": float(em_dos["ER_all"]),
                "ER_dos_micro_pop": float(em_dos["ER_all_micro_pop"]),
                **c_stats,
            }
        )

    cost_path = PROJECT_ROOT / "results" / "logs" / "evasion_cost_curves_cic2017.json"
    cost_data = json.loads(cost_path.read_text(encoding="utf-8"))
    cost_data["methods"]["LightGBM-Adv (BB+Transfer)"] = {
        "first_budget_reaching_50pct_ER_all": first_50_all,
        "first_budget_reaching_50pct_ER_dos": first_50_dos,
        "levels": curves,
    }
    cost_path.write_text(json.dumps(cost_data, indent=2), encoding="utf-8")
    print(
        f"[P1-D LightGBM-Adv (BB+Transfer)] ER_all={[round(x['ER_all'], 4) for x in curves]} | 50%_all={first_50_all}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run P1 optimization experiments.")
    parser.add_argument("--step", choices=["extreme-fpr", "unsw-tune", "unsw-ablations", "lgbm-cost", "all"], required=True)
    parser.add_argument("--no-apply-best", action="store_true")
    args = parser.parse_args()

    device = configure_runtime(max_threads=8)
    if args.step in ("extreme-fpr", "all"):
        run_extreme_fpr_ablations(device)
    if args.step in ("unsw-tune", "all"):
        run_unsw_val_tuning(device, apply_best=not args.no_apply_best)
    if args.step in ("unsw-ablations", "all"):
        run_unsw_ablations(device)
    if args.step in ("lgbm-cost", "all"):
        run_lgbm_cost_curve(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
