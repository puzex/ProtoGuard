"""Run 7 targeted RQ5 ablations + Dst Port shortcut audit on CIC-IDS2017 (n=3 seeds: 42, 43, 44)."""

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
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import MaskedNIDSWrapper, _evaluate_model, _select_caa_subset
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.losses.ac_trades import (
    ac_trades_loss,
    compute_beta_weights,
    compute_class_weights,
    compute_u_margin,
)
from src.models.backbones import ResNet1D
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed

# Fastest-first ordering across 7 targeted variants
ABLATION_VARIANTS = [
    "A6b_No_DstPort_FeatureMasking",
    "A5_Unconstrained_Inner",
    "A6_No_DstPort_ProtoGuard",
    "A3_No_Suppress",
    "A4_Hinge_Suppress",
    "A2_AllClass_Weights",
    "A1_Bidirectional",
]


def _compute_cui_all_class_weights(class_counts: np.ndarray, gamma: float = 0.999) -> torch.Tensor:
    """Naive Cui et al. (2019) Effective Number weights without benign w_b=1 conservation."""
    counts = np.asarray(class_counts, dtype=np.float64)
    present = counts > 0
    eff = np.zeros_like(counts, dtype=np.float64)
    eff[present] = (1.0 - gamma) / np.maximum(1.0 - np.power(gamma, counts[present]), 1e-12)
    num_present = float(present.sum())
    w = (num_present * eff / np.maximum(eff.sum(), 1e-12)).astype(np.float32)
    return torch.from_numpy(w)


def _a5_unconstrained_inner_protoguard_loss(
    model: nn.Module,
    x_phys: torch.Tensor,
    y: torch.Tensor,
    benign_idx: int,
    w_class: torch.Tensor,
    beta_class: torch.Tensor,
    scale: torch.Tensor,
    k1: float = 1.0,
    k2: float = 1.0,
    eps_norm: float = 0.25,
    steps: int = 5,
) -> torch.Tensor:
    """ProtoGuard outer unidirectional + conserved objective with unconstrained L_inf inner ball."""
    batch_size = x_phys.shape[0]
    w_dev = w_class.to(device=x_phys.device, dtype=torch.float32)
    beta_dev = beta_class.to(device=x_phys.device, dtype=torch.float32)

    logits_clean = model(x_phys)
    loss_clean = (w_dev[y] * F.cross_entropy(logits_clean, y, reduction="none")).mean()

    adv_mask = y != benign_idx
    if not adv_mask.any():
        return loss_clean

    x_sub = x_phys[adv_mask].detach()
    y_sub = y[adv_mask]
    scale_dev = scale.to(device=x_phys.device, dtype=torch.float32).reshape(1, -1)
    eps_phys = float(eps_norm) * scale_dev
    step_phys = (2.5 / float(max(1, int(steps)))) * eps_phys

    was_training = model.training
    saved_req = [p.requires_grad for p in model.parameters()]
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            log_p_clean_sub = F.log_softmax(model(x_sub), dim=-1)

        delta = (torch.rand_like(x_sub) * 2.0 - 1.0) * eps_phys
        for _ in range(int(steps)):
            delta.requires_grad_(True)
            logits_cand = model(x_sub + delta)
            log_p_cand = F.log_softmax(logits_cand, dim=-1)
            kl_in = F.kl_div(log_p_cand, log_p_clean_sub, reduction="none", log_target=True).sum(dim=-1)
            u_cand = compute_u_margin(logits_cand, benign_idx)
            log_q_cand = -F.softplus(-u_cand)
            obj = kl_in + float(k1) * log_q_cand
            grad = torch.autograd.grad(obj.sum(), delta, only_inputs=True)[0]
            with torch.no_grad():
                delta = delta.detach() + step_phys * grad.sign()
                delta = torch.minimum(torch.maximum(delta, -eps_phys), eps_phys)
        x_adv_sub = (x_sub + delta.detach()).detach()
    finally:
        for p, req in zip(model.parameters(), saved_req):
            p.requires_grad_(req)
        model.train(was_training)

    logits_adv = model(x_adv_sub)
    log_p_adv = F.log_softmax(logits_adv, dim=-1)
    log_p_clean_detached = F.log_softmax(logits_clean[adv_mask], dim=-1)
    kl_outer = F.kl_div(log_p_adv, log_p_clean_detached, reduction="none", log_target=True).sum(dim=-1)
    u_adv = compute_u_margin(logits_adv, benign_idx)
    h_adv = F.softplus(u_adv)

    rob_sub = beta_dev[y_sub] * (kl_outer + float(k2) * h_adv)
    rob_per_sample = torch.zeros(batch_size, dtype=torch.float32, device=x_phys.device)
    rob_per_sample[adv_mask] = rob_sub
    return loss_clean + rob_per_sample.mean()


def _build_variant_model(
    variant: str,
    norm: FixedAffineNorm,
    spec: FDDAGSpec,
    num_classes: int,
    train_cfg: dict[str, Any],
) -> nn.Module:
    in_dim = len(spec.feature_names)
    base = ResNet1D(
        norm=norm,
        in_dim=in_dim,
        num_classes=num_classes,
        hidden_dim=int(train_cfg.get("hidden_dim", 256)),
        num_blocks=int(train_cfg.get("num_blocks", 3)),
        dropout=float(train_cfg.get("dropout", 0.15)),
    )
    dst_port_idx = spec.index("Dst Port")
    if variant == "A6_No_DstPort_ProtoGuard":
        keep_mask = torch.ones(in_dim, dtype=torch.float32)
        keep_mask[dst_port_idx] = 0.0
        return MaskedNIDSWrapper(base, keep_mask)
    if variant == "A6b_No_DstPort_FeatureMasking":
        keep_mask = torch.zeros(in_dim, dtype=torch.float32)
        keep_indices = [i for i in spec.feature_masking_keep_indices() if i != dst_port_idx]
        keep_mask[keep_indices] = 1.0
        return MaskedNIDSWrapper(base, keep_mask)
    return base


def _train_variant(
    variant: str,
    train_ds: ParquetFlowDataset,
    norm: FixedAffineNorm,
    spec: FDDAGSpec,
    repair_op: Any,
    num_classes: int,
    benign_idx: int,
    class_counts: np.ndarray,
    train_cfg: dict[str, Any],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[nn.Module, float]:
    set_global_seed(seed)
    epochs = int(train_cfg.get("epochs", 12))
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    inner_steps = int(train_cfg.get("inner_steps", 5))
    use_feasible_scale = bool(train_cfg.get("use_feasible_scale", True))

    model = _build_variant_model(variant, norm, spec, num_classes, train_cfg).to(device)
    loader = create_dataloader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    gamma = float(train_cfg.get("gamma", 0.999))
    w_conserved = compute_class_weights(class_counts, benign_idx=benign_idx, gamma=gamma)
    w_cui_all = _compute_cui_all_class_weights(class_counts, gamma=gamma)
    beta_cls = compute_beta_weights(
        class_counts,
        benign_idx=benign_idx,
        beta0=float(train_cfg.get("beta0", 1.0)),
        eta=float(train_cfg.get("eta", 0.5)),
        beta_min=float(train_cfg.get("beta_min", 0.5)),
        beta_max=float(train_cfg.get("beta_max", 4.0)),
    )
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

            if variant == "A6b_No_DstPort_FeatureMasking":
                loss = F.cross_entropy(model(xb), yb)
            elif variant == "A5_Unconstrained_Inner":
                loss = _a5_unconstrained_inner_protoguard_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    benign_idx=benign_idx,
                    w_class=w_conserved,
                    beta_class=beta_cls,
                    scale=norm.scale,
                    k1=k1,
                    k2=k2,
                    eps_norm=0.25,
                    steps=inner_steps,
                )
            elif variant == "A1_Bidirectional":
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
                    unidirectional=False,
                    suppress_mode="softplus",
                    use_kl=True,
                    use_feasible_scale=use_feasible_scale,
                )
            elif variant == "A2_AllClass_Weights":
                loss, _ = ac_trades_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    benign_idx=benign_idx,
                    w_class=w_cui_all,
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
            elif variant == "A3_No_Suppress":
                loss, _ = ac_trades_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    benign_idx=benign_idx,
                    w_class=w_conserved,
                    beta_class=beta_cls,
                    repair_op=repair_op,
                    k1=k1,
                    k2=0.0,
                    steps=inner_steps,
                    step_size=step_size_vec,
                    unidirectional=True,
                    suppress_mode="none",
                    use_kl=True,
                    use_feasible_scale=use_feasible_scale,
                )
            elif variant == "A4_Hinge_Suppress":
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
                    suppress_mode="hinge",
                    hinge_margin=1.0,
                    use_kl=True,
                    use_feasible_scale=use_feasible_scale,
                )
            elif variant == "A6_No_DstPort_ProtoGuard":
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
                raise ValueError(f"Unknown ablation variant: {variant}")

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {variant} seed={seed}: {loss}")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        print(
            f"[{variant} seed={seed}] ep {epoch_idx + 1}/{epochs} "
            f"loss={running_loss / max(1, n_batches):.4f} ({time.perf_counter() - ep_t0:.1f}s)",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), float(time.perf_counter() - t0)


def _mean_std(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return {"n": int(arr.size), "mean": float(arr.mean()), "std": float(arr.std(ddof=ddof))}


def _summarize_variant_recs(recs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_seeds": len(recs),
        "clean_macro_f1": _mean_std([r["clean_macro_f1"] for r in recs]),
        "fixed_dr95_test_fpr": _mean_std([r["fixed_dr95_test_fpr"]["fpr"] for r in recs]),
        "fixed_dr99_test_fpr": _mean_std([r["fixed_dr99_test_fpr"]["fpr"] for r in recs]),
        "fpr_0.1pct": {
            "test_fpr": _mean_std([r["fpr_0.1pct"]["test_fpr_ci"]["fpr"] for r in recs]),
            "DR_clean": _mean_std([r["fpr_0.1pct"]["DR_clean"] for r in recs]),
            "minority_alert_recall": _mean_std([r["fpr_0.1pct"]["minority_alert_recall"] for r in recs]),
            "minority_fine_recall": _mean_std([r["fpr_0.1pct"]["minority_fine_recall"] for r in recs]),
            "cpgd_full_ER_all": _mean_std([r["fpr_0.1pct"]["cpgd_full"]["ER_all"] for r in recs]),
            "caa_ER_all": _mean_std([r["fpr_0.1pct"]["caa"]["ER_all"] for r in recs]),
            "caa_ER_micro_pop": _mean_std([r["fpr_0.1pct"]["caa"]["ER_all_micro_pop"] for r in recs]),
            "caa_ER_macro_pop": _mean_std([r["fpr_0.1pct"]["caa"]["ER_all_macro_pop"] for r in recs]),
            "union_ER_all": _mean_std([r["fpr_0.1pct"]["union"]["ER_all"] for r in recs]),
            "moeva2_ER_all": _mean_std([r["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for r in recs]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 7 targeted RQ5 ablations on CIC-IDS2017.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "cic2017.yaml"))
    parser.add_argument("--variants", nargs="+", default=ABLATION_VARIANTS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--caa-max-per-class", type=int, default=30)
    parser.add_argument("--caa-n-jobs", type=int, default=6)
    parser.add_argument("--moeva-n-jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results" / "logs" / "ablations_cic2017_summary.json"))
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    rt_cfg = cfg.get("runtime", {})
    device = configure_runtime(max_threads=int(rt_cfg.get("max_threads", 8)))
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

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "ablations_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "ablations_cic2017"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in args.seeds]
    records: dict[str, dict[int, dict[str, Any]]] = {v: {} for v in args.variants}

    for variant in args.variants:
        for seed in seeds:
            ckpt_path = ckpt_dir / f"{variant}_seed{seed}.pt"
            log_path = log_dir / f"{variant}_seed{seed}.json"

            if args.resume and log_path.exists() and ckpt_path.exists():
                with log_path.open("r", encoding="utf-8") as handle:
                    records[variant][seed] = json.load(handle)
                print(f"[ABLATION RESUME] Loaded {log_path}", flush=True)
                continue

            print(f"\n=== [CIC-IDS2017 Ablation] {variant} seed={seed} ===", flush=True)
            model, train_sec = _train_variant(
                variant=variant,
                train_ds=train_ds,
                norm=norm,
                spec=spec,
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
                method_name=variant,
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
            with log_path.open("w", encoding="utf-8") as handle:
                json.dump(rec, handle, indent=2)
            records[variant][seed] = rec
            p001 = rec["fpr_0.1pct"]
            print(
                f"[{variant} seed={seed}] F1={rec['clean_macro_f1']:.4f} "
                f"FPR={p001['test_fpr_ci']['fpr']:.5f} DR={p001['DR_clean']:.4f} "
                f"MinA/F={p001['minority_alert_recall']:.4f}/{p001['minority_fine_recall']:.4f} "
                f"CAA={p001['caa']['ER_all']:.4f} CPGD={p001['cpgd_full']['ER_all']:.4f} "
                f"Union={p001['union']['ER_all']:.4f} MoEvA2={p001['moeva2_score_bb']['ER_all']:.4f}",
                flush=True,
            )

    summary_variants: dict[str, Any] = {}
    for v in args.variants:
        recs = [records[v][s] for s in seeds if s in records[v]]
        if recs:
            summary_variants[v] = _summarize_variant_recs(recs)

    # Embed matched n=3 reference baselines & archived PI-FDN gate verdict for Table 6
    main_dir = PROJECT_ROOT / "results" / "logs" / "main_cic2017"
    references: dict[str, Any] = {}
    for ref_key, slug in (("ProtoGuard_Full", "protoguard"), ("Feature_Masking_Full", "feature_masking")):
        ref_recs = []
        for s in seeds:
            rp = main_dir / f"{slug}_seed{s}.json"
            if rp.exists():
                with rp.open("r", encoding="utf-8") as handle:
                    ref_recs.append(json.load(handle))
        if ref_recs:
            references[ref_key] = _summarize_variant_recs(ref_recs)

    pifdn_path = PROJECT_ROOT / "results" / "logs" / "pifdn_val_gate.json"
    pifdn_gate = None
    if pifdn_path.exists():
        with pifdn_path.open("r", encoding="utf-8") as handle:
            pifdn_gate = json.load(handle)

    out_payload = {
        "dataset": "cic2017",
        "backbone": "ResNet1D",
        "seeds": seeds,
        "references": references,
        "pifdn_val_gate_archive": pifdn_gate,
        "variants": summary_variants,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(out_payload, handle, indent=2)
    print(f"Saved RQ5 ablations summary to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
