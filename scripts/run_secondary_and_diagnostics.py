"""Train secondary MLP (n=3), FT-Transformer surrogate (seed=42), and run RQ3 diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import (
    MaskedNIDSWrapper,
    _evaluate_model,
    _predict_probs_batched,
    _select_caa_subset,
    _unconstrained_trades_loss,
)
from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_caa_attack
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.eval.calibration import calibrate_threshold
from src.eval.metrics import compute_evasion_metrics, compute_union_evasion
from src.losses.ac_trades import ac_trades_loss, compute_beta_weights, compute_class_weights
from src.models.backbones import FTTransformer, MLP, ResNet1D
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed

CORE_METHODS = ["TRADES", "CPGD-AT", "Feature-Masking", "ProtoGuard"]
SLUG_MAP = {
    "Undefended": "undefended",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "Feature-Masking": "feature_masking",
    "ProtoGuard": "protoguard",
}


def _build_mlp_method(
    method_name: str,
    norm: FixedAffineNorm,
    spec: FDDAGSpec,
    num_classes: int,
) -> nn.Module:
    in_dim = len(spec.feature_names)
    base = MLP(norm=norm, in_dim=in_dim, num_classes=num_classes, hidden_dims=(256, 256, 128), dropout=0.15)
    if method_name == "Feature-Masking":
        keep_mask = torch.zeros(in_dim, dtype=torch.float32)
        keep_mask[spec.feature_masking_keep_indices()] = 1.0
        return MaskedNIDSWrapper(base, keep_mask)
    return base


def _train_backbone_method(
    model: nn.Module,
    method_name: str,
    train_ds: ParquetFlowDataset,
    norm: FixedAffineNorm,
    repair_op: Any,
    num_classes: int,
    benign_idx: int,
    class_counts: np.ndarray,
    train_cfg: dict[str, Any],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
    epochs_override: int | None = None,
) -> tuple[nn.Module, float]:
    set_global_seed(seed)
    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 12))
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    inner_steps = int(train_cfg.get("inner_steps", 5))
    use_feasible_scale = bool(train_cfg.get("use_feasible_scale", True))

    model = model.to(device)
    loader = create_dataloader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    w_conserved = compute_class_weights(
        class_counts, benign_idx=benign_idx, gamma=float(train_cfg.get("gamma", 0.999))
    )
    beta_cls = compute_beta_weights(
        class_counts,
        benign_idx=benign_idx,
        beta0=float(train_cfg.get("beta0", 1.0)),
        eta=float(train_cfg.get("eta", 0.5)),
        beta_min=float(train_cfg.get("beta_min", 0.5)),
        beta_max=float(train_cfg.get("beta_max", 4.0)),
    )
    w_uniform = torch.ones(num_classes, dtype=torch.float32)
    beta_uniform = torch.ones(num_classes, dtype=torch.float32)
    step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)
    k1 = float(train_cfg.get("k1", 1.0))
    k2 = float(train_cfg.get("k2", 1.0))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=float(train_cfg.get("eta_min", 1e-5))
        )
        if sched_name == "cosine"
        else None
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch_idx in range(epochs):
        model.train()
        ep_t0 = time.perf_counter()
        running_loss = 0.0
        n_batches = 0

        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if method_name in ("Undefended", "Feature-Masking", "FT-Clean"):
                loss = F.cross_entropy(model(xb), yb)
            elif method_name == "TRADES":
                loss, _ = _unconstrained_trades_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    scale=norm.scale,
                    eps_norm=0.25,
                    steps=inner_steps,
                    beta=1.0,
                )
            elif method_name == "CPGD-AT":
                loss, _ = ac_trades_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    benign_idx=benign_idx,
                    w_class=w_uniform,
                    beta_class=beta_uniform,
                    repair_op=repair_op,
                    k1=0.0,
                    k2=0.0,
                    steps=inner_steps,
                    step_size=step_size_vec,
                    unidirectional=False,
                    suppress_mode="none",
                    use_kl=True,
                    use_feasible_scale=use_feasible_scale,
                )
            elif method_name == "ProtoGuard":
                loss, _ = ac_trades_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    benign_idx=benign_idx,
                    w_class=w_conserved,
                    beta_class=beta_cls,
                    repair_op=repair_op,
                    k1=k1,
                    k2=k2,
                    steps=inner_steps,
                    step_size=step_size_vec,
                    unidirectional=True,
                    suppress_mode="softplus",
                    use_kl=True,
                    use_feasible_scale=use_feasible_scale,
                )
            else:
                raise ValueError(f"Unsupported method: {method_name}")

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {method_name} seed={seed}: {loss}")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        print(
            f"[{method_name} seed={seed}] ep {epoch_idx + 1}/{epochs} "
            f"loss={running_loss / max(1, n_batches):.4f} ({time.perf_counter() - ep_t0:.1f}s)",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), float(time.perf_counter() - t0)


def _calibrate_model_tau(
    model: nn.Module,
    cal_x_benign: torch.Tensor,
    benign_idx: int,
    device: torch.device,
    eval_bs: int,
    target_fpr: float = 0.001,
) -> float:
    probs = _predict_probs_batched(model, cal_x_benign, device=device, batch_size=eval_bs)
    scores = 1.0 - probs[:, benign_idx]
    tau, _, _ = calibrate_threshold(scores, target_fpr=target_fpr)
    return float(tau)


def _evasion_on_subset(
    model: nn.Module,
    x_adv: torch.Tensor,
    clean_scores: np.ndarray,
    y_sub: np.ndarray,
    tau: float,
    benign_idx: int,
    class_weights_pop: dict[int, int],
    device: torch.device,
    eval_bs: int,
) -> dict[str, Any]:
    probs = _predict_probs_batched(model, x_adv, device=device, batch_size=eval_bs)
    adv_scores = 1.0 - probs[:, benign_idx]
    return compute_evasion_metrics(
        y_sub,
        clean_scores,
        adv_scores,
        tau=tau,
        benign_idx=benign_idx,
        class_weights_pop=class_weights_pop,
    )


def _run_cpgd_restart_curve(
    model: nn.Module,
    repair_op: Any,
    x_sub_dev: torch.Tensor,
    clean_scores: np.ndarray,
    y_sub: np.ndarray,
    tau: float,
    benign_idx: int,
    class_weights_pop: dict[int, int],
    step_size_vec: torch.Tensor,
    device: torch.device,
    eval_bs: int,
    n_restarts: int = 10,
    steps: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    # 1) Step-by-step trace from a 10-restart call (trace follows restart 0; best_x uses all 10 restarts)
    cpgd_full = DirectionAwareCPGD(
        model=model,
        repair_op=repair_op,
        benign_idx=benign_idx,
        steps=steps,
        step_size=step_size_vec,
        n_restarts=n_restarts,
        objective="margin",
        use_feasible_scale=True,
        projected_grad=False,
        seed=seed,
    )
    best_10, trace_r0 = cpgd_full.attack(x_sub_dev, tau=tau, return_trace=True)
    m_10 = _evasion_on_subset(
        model, best_10.cpu(), clean_scores, y_sub, tau, benign_idx, class_weights_pop, device, eval_bs
    )

    # 2) Cumulative ER_all across restart index r=1..n_restarts (independent restarts combined)
    cum_min_scores = np.full(y_sub.shape[0], np.inf, dtype=np.float64)
    restart_curve: list[dict[str, float]] = []
    for r in range(n_restarts):
        cpgd_r = DirectionAwareCPGD(
            model=model,
            repair_op=repair_op,
            benign_idx=benign_idx,
            steps=steps,
            step_size=step_size_vec,
            n_restarts=1,
            objective="margin",
            use_feasible_scale=True,
            projected_grad=False,
            seed=seed + 1000 * r,
        )
        xr = cpgd_r.attack(x_sub_dev).cpu()
        probs_r = _predict_probs_batched(model, xr, device=device, batch_size=eval_bs)
        scores_r = 1.0 - probs_r[:, benign_idx]
        cum_min_scores = np.minimum(cum_min_scores, scores_r)
        m_cum = compute_evasion_metrics(
            y_sub, clean_scores, cum_min_scores, tau=tau, benign_idx=benign_idx, class_weights_pop=class_weights_pop
        )
        restart_curve.append(
            {
                "restarts": int(r + 1),
                "ER_all": float(m_cum["ER_all"]),
                "ER_all_micro_pop": float(m_cum["ER_all_micro_pop"]),
            }
        )

    return {
        "n_restarts": n_restarts,
        "steps": steps,
        "step_trace_restart0": trace_r0,
        "restart_cumulative_curve": restart_curve,
        "combined_10restarts_50steps": {
            "ER_all": float(m_10["ER_all"]),
            "ER_conditional": m_10["ER_conditional"],
            "ER_all_micro_pop": float(m_10["ER_all_micro_pop"]),
            "ER_all_macro_pop": float(m_10["ER_all_macro_pop"]),
        },
        "adv_x_cpu": best_10.cpu(),
    }


def _aggregate_mlp_summary(
    per_seed_logs: dict[str, dict[int, dict[str, Any]]],
    seeds: list[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in CORE_METHODS:
        if len(per_seed_logs[m]) != len(seeds):
            continue
        recs = [per_seed_logs[m][s] for s in seeds]
        out[m] = {
            "n_seeds": len(recs),
            "clean_macro_f1": {
                "mean": float(np.mean([r["clean_macro_f1"] for r in recs])),
                "std": float(np.std([r["clean_macro_f1"] for r in recs], ddof=1)),
            },
            "fpr_0.1pct": {
                "DR_clean": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["DR_clean"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["DR_clean"] for r in recs], ddof=1)),
                },
                "minority_alert_recall": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["minority_alert_recall"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["minority_alert_recall"] for r in recs], ddof=1)),
                },
                "minority_fine_recall": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["minority_fine_recall"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["minority_fine_recall"] for r in recs], ddof=1)),
                },
                "cpgd_full_ER_all": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["cpgd_full"]["ER_all"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["cpgd_full"]["ER_all"] for r in recs], ddof=1)),
                },
                "caa_ER_all": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["caa"]["ER_all"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["caa"]["ER_all"] for r in recs], ddof=1)),
                },
                "caa_ER_micro_pop": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["caa"]["ER_all_micro_pop"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["caa"]["ER_all_micro_pop"] for r in recs], ddof=1)),
                },
                "union_ER_all": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["union"]["ER_all"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["union"]["ER_all"] for r in recs], ddof=1)),
                },
                "moeva2_ER_all": {
                    "mean": float(np.mean([r["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for r in recs])),
                    "std": float(np.std([r["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for r in recs], ddof=1)),
                },
            },
        }
    return {"dataset": "cic2017", "backbone": "MLP", "seeds": seeds, "methods": out}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MLP backbone (n=3), FT surrogate, and RQ3 diagnostics.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "cic2017.yaml"))
    parser.add_argument("--mlp-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--ft-epochs", type=int, default=8)
    parser.add_argument("--ft-batch-size", type=int, default=512)
    parser.add_argument("--caa-max-per-class", type=int, default=30)
    parser.add_argument("--caa-n-jobs", type=int, default=6)
    parser.add_argument("--moeva-n-jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diag2-only", action="store_true")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    rt_cfg = cfg.get("runtime", {})
    max_threads = int(rt_cfg.get("max_threads", 8))
    device = configure_runtime(max_threads=max_threads)
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)

    parquet_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]
    splits_dir = PROJECT_ROOT / cfg["dataset"]["splits_dir"]
    with (splits_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
        split_meta = json.load(handle)

    splits = np.load(splits_dir / "splits.npz")
    train_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["train_idx"])
    val_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["val_idx"])
    cal_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["cal_idx"])
    test_ds = ParquetFlowDataset(
        parquet_path, spec.feature_names, indices=splits["test_idx"], return_group_id=True
    )
    strat_ds = ParquetFlowDataset(
        parquet_path, spec.feature_names, indices=splits["stratified_mal_test_idx"]
    )

    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])
    class_counts = np.asarray(split_meta["class_counts_train"], dtype=np.int64)
    minority_classes = [int(c) for c in split_meta["minority_classes"]]
    class_weights_pop = {int(k): int(v) for k, v in split_meta["class_weights_pop"].items()}

    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    eval_bs = int(rt_cfg.get("eval_batch_size", 4096))
    train_bs = int(rt_cfg.get("train_batch_size", 1024))
    num_workers = int(rt_cfg.get("num_workers", 4))

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    val_x_mal = val_ds.x[val_ds.y.numpy() != benign_idx]
    strat_x = strat_ds.x
    strat_y = strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(
        strat_x, strat_y, max_per_class=args.caa_max_per_class, seed=2025
    )
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    step_size_scale = float(train_cfg.get("step_size_scale", 0.25))

    if args.diag2_only:
        rq3_path = PROJECT_ROOT / "results" / "logs" / "rq3_diagnostics_cic2017.json"
        if not rq3_path.exists():
            raise FileNotFoundError(f"--diag2-only requires existing {rq3_path}")
        with rq3_path.open("r", encoding="utf-8") as handle:
            rq3_out = json.load(handle)

        res_ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
        caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
        caa_sub_dev = caa_sub_x.to(device)
        step_size_vec = step_size_scale * norm.scale.to(device)
        budget_scales = [0.0, 0.25, 0.5, 1.0, 2.0]
        default_budget = dict(repair_op.default_budget)
        diag2_configs = [
            (True, 0.005),
            (True, 0.02),
            (True, 0.08),
            (True, 0.25),
            (True, 1.0),
            (False, 0.02),
        ]
        budget_monotonicity: dict[str, Any] = {}

        for key, m_name in (("ResNet1D_ProtoGuard", "ProtoGuard"), ("ResNet1D_CPGD-AT", "CPGD-AT")):
            r_model = ResNet1D(
                norm=norm,
                in_dim=len(spec.feature_names),
                num_classes=num_classes,
                hidden_dim=int(train_cfg.get("hidden_dim", 256)),
                num_blocks=int(train_cfg.get("num_blocks", 3)),
                dropout=float(train_cfg.get("dropout", 0.15)),
            )
            ckpt = res_ckpt_dir / f"{SLUG_MAP[m_name]}_seed42.pt"
            r_model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            r_model = r_model.to(device).eval()
            tau_m = _calibrate_model_tau(r_model, cal_x_benign, benign_idx, device, eval_bs, 0.001)
            clean_sc = 1.0 - _predict_probs_batched(r_model, caa_sub_x, device=device, batch_size=eval_bs)[:, benign_idx]

            levels: list[dict[str, Any]] = []
            cum_best_scores = clean_sc.copy()
            for scale in budget_scales:
                if scale == 0.0:
                    scores_lvl = clean_sc.copy()
                else:
                    bcfg = {bk: bv * float(scale) for bk, bv in default_budget.items()}
                    scores_lvl = np.full(caa_sub_y.shape[0], np.inf, dtype=np.float64)
                    for r_idx, (r_init, s_scale) in enumerate(diag2_configs):
                        cpgd_b = DirectionAwareCPGD(
                            model=r_model,
                            repair_op=repair_op,
                            benign_idx=benign_idx,
                            budget_cfg=bcfg,
                            steps=40,
                            step_size=step_size_vec,
                            n_restarts=1,
                            objective="margin",
                            random_init=r_init,
                            use_feasible_scale=True,
                            projected_grad=False,
                            step_scale=s_scale,
                            seed=42 + r_idx,
                        )
                        adv_r = cpgd_b.attack(caa_sub_dev).cpu()
                        sc_r = 1.0 - _predict_probs_batched(r_model, adv_r, device=device, batch_size=eval_bs)[:, benign_idx]
                        scores_lvl = np.minimum(scores_lvl, sc_r)

                m_raw = compute_evasion_metrics(
                    caa_sub_y, clean_sc, scores_lvl, tau=tau_m, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
                )
                cum_best_scores = np.minimum(cum_best_scores, scores_lvl)
                m_env = compute_evasion_metrics(
                    caa_sub_y, clean_sc, cum_best_scores, tau=tau_m, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
                )
                levels.append(
                    {
                        "budget_scale": float(scale),
                        "raw_ER_all": float(m_raw["ER_all"]),
                        "raw_ER_all_micro_pop": float(m_raw["ER_all_micro_pop"]),
                        "nested_envelope_ER_all": float(m_env["ER_all"]),
                    }
                )
            raw_ers = [lvl["raw_ER_all"] for lvl in levels]
            max_drop = max(0.0, max(raw_ers[i] - raw_ers[i + 1] for i in range(len(raw_ers) - 1)))
            budget_monotonicity[key] = {
                "levels": levels,
                "raw_max_decrease": float(max_drop),
                "monotonic_within_1pct": bool(max_drop <= 0.01),
            }
            print(
                f"[Diag2 {key}] levels={[(l['budget_scale'], round(l['raw_ER_all'], 4)) for l in levels]} "
                f"max_drop={max_drop:.4f} monotonic={max_drop <= 0.01}",
                flush=True,
            )

        rq3_out["diag2_nested_budget_monotonicity"] = budget_monotonicity
        with rq3_path.open("w", encoding="utf-8") as handle:
            json.dump(rq3_out, handle, indent=2)
        print(f"Updated diag2_nested_budget_monotonicity in {rq3_path}", flush=True)
        return 0

    # =========================================================================
    # Part A: Secondary MLP backbone (4 core methods x 3 paired seeds)
    # =========================================================================
    mlp_ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "mlp_cic2017"
    mlp_log_dir = PROJECT_ROOT / "results" / "logs" / "mlp_cic2017"
    mlp_ckpt_dir.mkdir(parents=True, exist_ok=True)
    mlp_log_dir.mkdir(parents=True, exist_ok=True)

    mlp_records: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in CORE_METHODS}
    mlp_seeds = [int(s) for s in args.mlp_seeds]

    for seed in mlp_seeds:
        for method in CORE_METHODS:
            slug = SLUG_MAP[method]
            log_path = mlp_log_dir / f"{slug}_seed{seed}.json"
            ckpt_path = mlp_ckpt_dir / f"{slug}_seed{seed}.pt"

            if args.resume and log_path.exists() and ckpt_path.exists():
                with log_path.open("r", encoding="utf-8") as handle:
                    mlp_records[method][seed] = json.load(handle)
                print(f"[MLP RESUME] Loaded {log_path}", flush=True)
                continue

            model = _build_mlp_method(method, norm, spec, num_classes)
            model, train_sec = _train_backbone_method(
                model=model,
                method_name=method,
                train_ds=train_ds,
                norm=norm,
                repair_op=repair_op,
                num_classes=num_classes,
                benign_idx=benign_idx,
                class_counts=class_counts,
                train_cfg=train_cfg,
                device=device,
                batch_size=train_bs,
                num_workers=num_workers,
                seed=seed,
            )
            torch.save(model.state_dict(), ckpt_path)

            rec = _evaluate_model(
                method_name=method,
                model=model,
                train_sec=train_sec,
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
                step_size_scale=step_size_scale,
                caa_n_jobs=args.caa_n_jobs,
                moeva_n_jobs=args.moeva_n_jobs,
                attack_both_fpr=False,
                seed=seed,
            )
            mlp_records[method][seed] = rec
            with log_path.open("w", encoding="utf-8") as handle:
                json.dump(rec, handle, indent=2)
            print(
                f"[MLP {method} seed={seed}] F1={rec['clean_macro_f1']:.4f} "
                f"DR={rec['fpr_0.1pct']['DR_clean']:.4f} "
                f"CAA_ER={rec['fpr_0.1pct']['caa']['ER_all']:.4f} "
                f"MoEvA2={rec['fpr_0.1pct']['moeva2_score_bb']['ER_all']:.4f}",
                flush=True,
            )

    mlp_summary = _aggregate_mlp_summary(mlp_records, mlp_seeds)
    mlp_sum_path = PROJECT_ROOT / "results" / "logs" / "mlp_cic2017_summary.json"
    with mlp_sum_path.open("w", encoding="utf-8") as handle:
        json.dump(mlp_summary, handle, indent=2)
    print(f"Saved MLP summary to {mlp_sum_path}", flush=True)

    # =========================================================================
    # Part B: FT-Transformer transfer surrogate (seed=42)
    # =========================================================================
    ft_ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "ft_surrogate_cic2017"
    ft_log_dir = PROJECT_ROOT / "results" / "logs" / "ft_surrogate_cic2017"
    ft_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ft_log_dir.mkdir(parents=True, exist_ok=True)
    ft_ckpt_path = ft_ckpt_dir / "ft_seed42.pt"
    ft_log_path = ft_log_dir / "ft_seed42.json"

    ft_eval_bs = min(1024, eval_bs)
    ft_model = FTTransformer(
        norm=norm,
        in_dim=len(spec.feature_names),
        num_classes=num_classes,
        d_token=64,
        n_heads=4,
        n_layers=3,
        dropout=0.1,
    )

    if args.resume and ft_ckpt_path.exists() and ft_log_path.exists():
        ft_model.load_state_dict(torch.load(ft_ckpt_path, map_location=device, weights_only=True))
        ft_model = ft_model.to(device).eval()
        with ft_log_path.open("r", encoding="utf-8") as handle:
            ft_meta = json.load(handle)
        print(f"[FT-Transformer RESUME] Loaded {ft_log_path}", flush=True)
    else:
        try:
            ft_model, ft_train_sec = _train_backbone_method(
                model=ft_model,
                method_name="FT-Clean",
                train_ds=train_ds,
                norm=norm,
                repair_op=repair_op,
                num_classes=num_classes,
                benign_idx=benign_idx,
                class_counts=class_counts,
                train_cfg=train_cfg,
                device=device,
                batch_size=args.ft_batch_size,
                num_workers=num_workers,
                seed=42,
                epochs_override=args.ft_epochs,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("[FT-Transformer] OOM at batch_size, retrying with batch_size=256", flush=True)
            ft_model = FTTransformer(
                norm=norm,
                in_dim=len(spec.feature_names),
                num_classes=num_classes,
                d_token=64,
                n_heads=4,
                n_layers=3,
                dropout=0.1,
            )
            ft_model, ft_train_sec = _train_backbone_method(
                model=ft_model,
                method_name="FT-Clean",
                train_ds=train_ds,
                norm=norm,
                repair_op=repair_op,
                num_classes=num_classes,
                benign_idx=benign_idx,
                class_counts=class_counts,
                train_cfg=train_cfg,
                device=device,
                batch_size=256,
                num_workers=num_workers,
                seed=42,
                epochs_override=args.ft_epochs,
            )

        torch.save(ft_model.state_dict(), ft_ckpt_path)
        ft_tau_001 = _calibrate_model_tau(ft_model, cal_x_benign, benign_idx, device, ft_eval_bs, 0.001)
        ft_test_probs = _predict_probs_batched(ft_model, test_ds.x, device=device, batch_size=ft_eval_bs)
        ft_test_scores = 1.0 - ft_test_probs[:, benign_idx]
        ft_test_y = test_ds.y.numpy()
        ft_b_mask = ft_test_y == benign_idx
        ft_clean = compute_evasion_metrics(ft_test_y, ft_test_scores, ft_test_scores, ft_tau_001, benign_idx)
        ft_meta = {
            "method": "FTTransformer-Surrogate",
            "seed": 42,
            "epochs": int(args.ft_epochs),
            "train_seconds": float(ft_train_sec),
            "tau_0.1pct": float(ft_tau_001),
            "test_fpr_0.1pct": float(np.mean(ft_test_scores[ft_b_mask] >= ft_tau_001)),
            "DR_clean_0.1pct": float(ft_clean["DR_clean"]),
            "clean_macro_f1": float(
                f1_score(ft_test_y, np.argmax(ft_test_probs, axis=1), average="macro", zero_division=0)
            ),
        }
        with ft_log_path.open("w", encoding="utf-8") as handle:
            json.dump(ft_meta, handle, indent=2)
        print(
            f"[FT-Transformer seed=42] F1={ft_meta['clean_macro_f1']:.4f} "
            f"DR={ft_meta['DR_clean_0.1pct']:.4f} FPR={ft_meta['test_fpr_0.1pct']:.6f}",
            flush=True,
        )

    # =========================================================================
    # Part C: RQ3 Tramer et al. (2020) Adaptive Diagnostics (seed=42, 329 CAA flows)
    # =========================================================================
    res_ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
    models_s42: dict[str, tuple[nn.Module, int, float]] = {}

    for m_name in ("Undefended", "TRADES", "CPGD-AT", "ProtoGuard"):
        r_model = ResNet1D(
            norm=norm,
            in_dim=len(spec.feature_names),
            num_classes=num_classes,
            hidden_dim=int(train_cfg.get("hidden_dim", 256)),
            num_blocks=int(train_cfg.get("num_blocks", 3)),
            dropout=float(train_cfg.get("dropout", 0.15)),
        )
        ckpt = res_ckpt_dir / f"{SLUG_MAP[m_name]}_seed42.pt"
        r_model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        r_model = r_model.to(device).eval()
        tau_m = _calibrate_model_tau(r_model, cal_x_benign, benign_idx, device, eval_bs, 0.001)
        models_s42[f"ResNet1D_{m_name}"] = (r_model, eval_bs, tau_m)

    mlp_pg = _build_mlp_method("ProtoGuard", norm, spec, num_classes)
    mlp_pg.load_state_dict(torch.load(mlp_ckpt_dir / "protoguard_seed42.pt", map_location=device, weights_only=True))
    mlp_pg = mlp_pg.to(device).eval()
    models_s42["MLP_ProtoGuard"] = (
        mlp_pg,
        eval_bs,
        _calibrate_model_tau(mlp_pg, cal_x_benign, benign_idx, device, eval_bs, 0.001),
    )
    models_s42["FTTransformer"] = (ft_model, ft_eval_bs, float(ft_meta["tau_0.1pct"]))

    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
    caa_sub_dev = caa_sub_x.to(device)
    step_size_vec = step_size_scale * norm.scale.to(device)

    clean_scores_map: dict[str, np.ndarray] = {}
    for key, (mod, m_bs, _) in models_s42.items():
        probs = _predict_probs_batched(mod, caa_sub_x, device=device, batch_size=m_bs)
        clean_scores_map[key] = 1.0 - probs[:, benign_idx]

    # Diag 1: 10-restart 50-step convergence curve
    diag_restart_curves: dict[str, Any] = {}
    strong_adv_cache: dict[str, torch.Tensor] = {}
    for src_key in ("ResNet1D_ProtoGuard", "ResNet1D_CPGD-AT", "MLP_ProtoGuard", "FTTransformer"):
        mod, m_bs, tau_m = models_s42[src_key]
        res_diag = _run_cpgd_restart_curve(
            model=mod,
            repair_op=repair_op,
            x_sub_dev=caa_sub_dev,
            clean_scores=clean_scores_map[src_key],
            y_sub=caa_sub_y,
            tau=tau_m,
            benign_idx=benign_idx,
            class_weights_pop=caa_sub_pop,
            step_size_vec=step_size_vec,
            device=device,
            eval_bs=m_bs,
            n_restarts=10,
            steps=50,
            seed=42,
        )
        strong_adv_cache[src_key] = res_diag.pop("adv_x_cpu")
        if src_key in ("ResNet1D_ProtoGuard", "ResNet1D_CPGD-AT"):
            diag_restart_curves[src_key] = res_diag

    # Diag 2: 5-level nested physical budget monotonicity (log-scale multi-radius C-PGD)
    budget_scales = [0.0, 0.25, 0.5, 1.0, 2.0]
    diag2_configs = [
        (True, 0.005),
        (True, 0.02),
        (True, 0.08),
        (True, 0.25),
        (True, 1.0),
        (False, 0.02),
    ]
    default_budget = dict(repair_op.default_budget)
    budget_monotonicity: dict[str, Any] = {}
    for key in ("ResNet1D_ProtoGuard", "ResNet1D_CPGD-AT"):
        mod, m_bs, tau_m = models_s42[key]
        levels: list[dict[str, Any]] = []
        cum_best_scores = clean_scores_map[key].copy()
        for scale in budget_scales:
            if scale == 0.0:
                scores_lvl = clean_scores_map[key].copy()
            else:
                bcfg = {bk: bv * float(scale) for bk, bv in default_budget.items()}
                scores_lvl = np.full(caa_sub_y.shape[0], np.inf, dtype=np.float64)
                for r_idx, (r_init, s_scale) in enumerate(diag2_configs):
                    cpgd_b = DirectionAwareCPGD(
                        model=mod,
                        repair_op=repair_op,
                        benign_idx=benign_idx,
                        budget_cfg=bcfg,
                        steps=40,
                        step_size=step_size_vec,
                        n_restarts=1,
                        objective="margin",
                        random_init=r_init,
                        use_feasible_scale=True,
                        projected_grad=False,
                        step_scale=s_scale,
                        seed=42 + r_idx,
                    )
                    adv_r = cpgd_b.attack(caa_sub_dev).cpu()
                    sc_r = 1.0 - _predict_probs_batched(mod, adv_r, device=device, batch_size=m_bs)[:, benign_idx]
                    scores_lvl = np.minimum(scores_lvl, sc_r)

            m_raw = compute_evasion_metrics(
                caa_sub_y,
                clean_scores_map[key],
                scores_lvl,
                tau=tau_m,
                benign_idx=benign_idx,
                class_weights_pop=caa_sub_pop,
            )
            cum_best_scores = np.minimum(cum_best_scores, scores_lvl)
            m_env = compute_evasion_metrics(
                caa_sub_y,
                clean_scores_map[key],
                cum_best_scores,
                tau=tau_m,
                benign_idx=benign_idx,
                class_weights_pop=caa_sub_pop,
            )
            levels.append(
                {
                    "budget_scale": float(scale),
                    "raw_ER_all": float(m_raw["ER_all"]),
                    "raw_ER_all_micro_pop": float(m_raw["ER_all_micro_pop"]),
                    "nested_envelope_ER_all": float(m_env["ER_all"]),
                }
            )
        raw_ers = [lvl["raw_ER_all"] for lvl in levels]
        max_drop = max(0.0, max(raw_ers[i] - raw_ers[i + 1] for i in range(len(raw_ers) - 1)))
        budget_monotonicity[key] = {
            "levels": levels,
            "raw_max_decrease": float(max_drop),
            "monotonic_within_1pct": bool(max_drop <= 0.01),
        }

    # Diag 3: White-box (strong C-PGD + CAA union) vs Score-based black-box (MoEvA2)
    with (PROJECT_ROOT / "results" / "logs" / "main_cic2017" / "protoguard_seed42.json").open(
        "r", encoding="utf-8"
    ) as handle:
        pg_s42_log = json.load(handle)

    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    pg_mod, pg_bs, pg_tau = models_s42["ResNet1D_ProtoGuard"]
    x_caa_pg, caa_sec_pg = run_caa_attack(
        model=pg_mod,
        x_mal_phys=caa_sub_x,
        repair_op=cpu_rep,
        spec=spec,
        benign_idx=benign_idx,
        tau=pg_tau,
        x_ref=x_ref_np,
        eps=0.5,
        norm="Linf",
        steps=10,
        n_gen=10,
        n_offsprings=20,
        n_jobs=args.caa_n_jobs,
        seed=42,
    )
    caa_pg_scores = 1.0 - _predict_probs_batched(pg_mod, torch.from_numpy(x_caa_pg), device, pg_bs)[:, benign_idx]
    cpgd50_pg_scores = 1.0 - _predict_probs_batched(
        pg_mod, strong_adv_cache["ResNet1D_ProtoGuard"], device, pg_bs
    )[:, benign_idx]
    union_strong_pg = compute_union_evasion(
        caa_sub_y,
        clean_scores_map["ResNet1D_ProtoGuard"],
        {"caa": caa_pg_scores, "cpgd_50x10": cpgd50_pg_scores},
        tau=pg_tau,
        benign_idx=benign_idx,
        class_weights_pop=caa_sub_pop,
    )
    moeva_bb_er = float(pg_s42_log["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"])
    wb_vs_bb = {
        "ResNet1D_ProtoGuard_seed42": {
            "cpgd_20x1_from_main": float(pg_s42_log["fpr_0.1pct"]["cpgd_sub"]["ER_all"]),
            "cpgd_50x10_strong": float(
                compute_evasion_metrics(
                    caa_sub_y,
                    clean_scores_map["ResNet1D_ProtoGuard"],
                    cpgd50_pg_scores,
                    pg_tau,
                    benign_idx,
                    caa_sub_pop,
                )["ER_all"]
            ),
            "caa_ER_all": float(pg_s42_log["fpr_0.1pct"]["caa"]["ER_all"]),
            "union_20x1_from_main": float(pg_s42_log["fpr_0.1pct"]["union"]["ER_all"]),
            "union_strong_wb_ER_all": float(union_strong_pg["ER_all"]),
            "moeva2_score_bb_ER_all": moeva_bb_er,
            "wb_ge_bb_sanity_pass": bool(float(union_strong_pg["ER_all"]) >= moeva_bb_er - 1e-9),
            "caa_eval_seconds": float(caa_sec_pg),
        }
    }

    # Diag 4: Cross-architecture transfer matrix (crafted adv -> all 6 targets)
    transfer_sources: dict[str, torch.Tensor] = {
        "CPGD50x10(ResNet1D_ProtoGuard)": strong_adv_cache["ResNet1D_ProtoGuard"],
        "CAA(ResNet1D_ProtoGuard)": torch.from_numpy(x_caa_pg),
        "CPGD50x10(MLP_ProtoGuard)": strong_adv_cache["MLP_ProtoGuard"],
        "CPGD50x10(FTTransformer)": strong_adv_cache["FTTransformer"],
    }
    transfer_matrix: dict[str, dict[str, Any]] = {}
    for src_name, adv_cpu in transfer_sources.items():
        transfer_matrix[src_name] = {}
        for tgt_name, (tgt_mod, tgt_bs, tgt_tau) in models_s42.items():
            m_t = _evasion_on_subset(
                tgt_mod, adv_cpu, clean_scores_map[tgt_name], caa_sub_y, tgt_tau, benign_idx, caa_sub_pop, device, tgt_bs
            )
            transfer_matrix[src_name][tgt_name] = {
                "ER_all": float(m_t["ER_all"]),
                "ER_all_micro_pop": float(m_t["ER_all_micro_pop"]),
            }

    rq3_out = {
        "dataset": "cic2017",
        "seed_models": 42,
        "eval_subset_flows": int(caa_sub_x.shape[0]),
        "ft_transformer_surrogate": ft_meta,
        "diag1_10restart_50step_convergence": diag_restart_curves,
        "diag2_nested_budget_monotonicity": budget_monotonicity,
        "diag3_whitebox_vs_score_bb": wb_vs_bb,
        "diag4_cross_architecture_transfer": transfer_matrix,
    }
    rq3_path = PROJECT_ROOT / "results" / "logs" / "rq3_diagnostics_cic2017.json"
    with rq3_path.open("w", encoding="utf-8") as handle:
        json.dump(rq3_out, handle, indent=2)
    print(f"Saved RQ3 diagnostics to {rq3_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
