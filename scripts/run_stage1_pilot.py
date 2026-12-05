"""Stage-1 1-seed pilot runner: 5 methods + low-FPR calibration + C-PGD & CAA timing."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_caa_attack
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import ConstraintRepairOperator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.data.preprocess import convert_cic_csv_to_parquet, create_anti_leakage_splits
from src.data.synthetic import generate_synthetic_cic_csv
from src.eval.calibration import (
    calibrate_threshold,
    cluster_bootstrap_fpr_ci,
    exact_binomial_ci,
)
from src.eval.metrics import (
    compute_evasion_metrics,
    compute_minority_recall,
    compute_union_evasion,
)
from src.losses.ac_trades import (
    ac_trades_loss,
    compute_beta_weights,
    compute_class_weights,
    compute_u_margin,
)
from src.models.backbones import ResNet1D
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed


class MaskedNIDSWrapper(nn.Module):
    """Feature-Masking wrapper zeroing non-frozen features before physical-space backbone."""

    def __init__(self, inner_model: nn.Module, keep_mask: torch.Tensor) -> None:
        super().__init__()
        self.inner_model = inner_model
        self.register_buffer("keep_mask", keep_mask.reshape(1, -1).to(dtype=torch.float32))

    def forward(self, x_phys: torch.Tensor) -> torch.Tensor:
        return self.inner_model(x_phys * self.keep_mask.to(device=x_phys.device))

    def predict_proba(self, x_phys: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x_phys), dim=-1)

    def malicious_score(self, x_phys: torch.Tensor, benign_idx: int) -> torch.Tensor:
        logits = self.forward(x_phys)
        return torch.sigmoid(-compute_u_margin(logits, benign_idx))


def _unconstrained_trades_loss(
    model: nn.Module,
    x_phys: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    eps_norm: float = 0.25,
    step_norm: float = 0.07,
    steps: int = 7,
    beta: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits_clean = model(x_phys)
    loss_clean = F.cross_entropy(logits_clean, y)

    scale_dev = scale.to(device=x_phys.device, dtype=torch.float32).reshape(1, -1)
    eps_phys = float(eps_norm) * scale_dev
    step_phys = float(step_norm) * scale_dev

    was_training = model.training
    saved_req = [p.requires_grad for p in model.parameters()]
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            log_p_clean = F.log_softmax(model(x_phys), dim=-1)
        delta = (torch.rand_like(x_phys) * 2.0 - 1.0) * eps_phys
        for _ in range(steps):
            delta.requires_grad_(True)
            log_p_adv = F.log_softmax(model(x_phys + delta), dim=-1)
            kl = F.kl_div(log_p_adv, log_p_clean, reduction="sum", log_target=True)
            grad = torch.autograd.grad(kl, delta, only_inputs=True)[0]
            with torch.no_grad():
                delta = torch.clamp(delta.detach() + step_phys * grad.sign(), -eps_phys, eps_phys)
        x_adv = (x_phys + delta.detach()).detach()
    finally:
        for p, req in zip(model.parameters(), saved_req):
            p.requires_grad_(req)
        model.train(was_training)

    loss_rob = float(beta) * F.kl_div(
        F.log_softmax(model(x_adv), dim=-1),
        F.log_softmax(logits_clean, dim=-1),
        reduction="batchmean",
        log_target=True,
    )
    loss_total = loss_clean + loss_rob
    return loss_total, {
        "loss_total": float(loss_total.detach().item()),
        "loss_clean": float(loss_clean.detach().item()),
        "loss_rob": float(loss_rob.detach().item()),
    }


@torch.no_grad()
def _predict_probs_batched(
    model: nn.Module,
    x_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    probs_list: list[np.ndarray] = []
    for start in range(0, x_cpu.shape[0], batch_size):
        xb = x_cpu[start : start + batch_size].to(device=device, dtype=torch.float32)
        logits = model(xb)
        probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def _train_single_method(
    method_name: str,
    train_ds: ParquetFlowDataset,
    norm: FixedAffineNorm,
    in_dim: int,
    num_classes: int,
    benign_idx: int,
    class_counts: np.ndarray,
    spec: FDDAGSpec,
    repair_op: ConstraintRepairOperator,
    train_cfg: dict[str, Any],
    device: torch.device,
    epochs: int,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> tuple[nn.Module, float]:
    set_global_seed(seed)
    base_model = ResNet1D(
        norm=norm,
        in_dim=in_dim,
        num_classes=num_classes,
        hidden_dim=int(train_cfg.get("hidden_dim", 256)),
        num_blocks=int(train_cfg.get("num_blocks", 3)),
        dropout=float(train_cfg.get("dropout", 0.15)),
    )

    if method_name == "Feature-Masking":
        keep_mask = torch.zeros(in_dim, dtype=torch.float32)
        keep_mask[spec.feature_masking_keep_indices()] = 1.0
        model: nn.Module = MaskedNIDSWrapper(base_model, keep_mask).to(device)
    else:
        model = base_model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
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
    inner_steps = int(train_cfg.get("inner_steps", 7))
    k1 = float(train_cfg.get("k1", 1.0))
    k2 = float(train_cfg.get("k2", 1.0))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch_idx in range(epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if method_name in ("Undefended", "Feature-Masking"):
                loss = F.cross_entropy(model(xb), yb)
            elif method_name == "TRADES":
                loss, _ = _unconstrained_trades_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    scale=norm.scale,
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
                )
            else:
                raise ValueError(f"Unknown method: {method_name}")

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {method_name}: {loss}")
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach().item())
            n_batches += 1
        print(
            f"[{method_name}] epoch {epoch_idx + 1}/{epochs} avg_loss={running_loss / max(1, n_batches):.4f}",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    return model.eval(), float(train_sec)


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    rt_cfg = cfg.get("runtime", {})
    device = configure_runtime(max_threads=int(rt_cfg.get("max_threads", 8)))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = ConstraintRepairOperator(spec)

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    try:
        if args.synthetic:
            temp_ctx = tempfile.TemporaryDirectory()
            tmp_root = Path(temp_ctx.name)
            csv_path = tmp_root / "synthetic_cic2017.csv"
            parquet_path = tmp_root / "cic2017.parquet"
            splits_dir = tmp_root / "splits"
            generate_synthetic_cic_csv(csv_path, n_benign=8000, n_attempted=200, seed=args.seed, fd_dag_spec=spec)
            convert_cic_csv_to_parquet(csv_path, parquet_path, spec, cfg, chunksize=50_000)
            split_meta = create_anti_leakage_splits(
                parquet_path,
                splits_dir,
                benign_label_id=0,
                min_benign_cal=3000,
                min_benign_test=3000,
                max_stratified_per_class=500,
                seed=args.seed,
            )
        else:
            parquet_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]
            splits_dir = PROJECT_ROOT / cfg["dataset"]["splits_dir"]
            with (splits_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
                split_meta = json.load(handle)

        splits = np.load(splits_dir / "splits.npz")
        train_idx = splits["train_idx"]
        cal_idx = splits["cal_idx"]
        test_idx = splits["test_idx"]
        strat_mal_idx = splits["stratified_mal_test_idx"]

        num_workers = 0 if args.synthetic else int(rt_cfg.get("num_workers", 4))
        train_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=train_idx)
        cal_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=cal_idx)
        test_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=test_idx, return_group_id=True)
        strat_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=strat_mal_idx)

        benign_idx = int(split_meta["benign_label_id"])
        num_classes = int(split_meta["num_classes"])
        class_counts = np.asarray(split_meta["class_counts_train"], dtype=np.int64)
        minority_classes = [int(c) for c in split_meta["minority_classes"]]
        class_weights_pop = {int(k): int(v) for k, v in split_meta["class_weights_pop"].items()}

        norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "robust")))
        eval_bs = int(rt_cfg.get("eval_batch_size", 4096))
        train_bs = int(rt_cfg.get("train_batch_size", 1024))

        cal_benign_mask = cal_ds.y.numpy() == benign_idx
        cal_x_benign = cal_ds.x[cal_benign_mask]

        test_y_np = test_ds.y.numpy()
        test_groups_np = test_ds.group_ids
        strat_x = strat_ds.x
        strat_y_np = strat_ds.y.numpy()

        # Class-stratified round-robin selection for CAA subset
        if args.caa_samples > 0 and strat_x.shape[0] > args.caa_samples:
            rng_sub = np.random.default_rng(args.seed)
            buckets: list[list[int]] = []
            for c_id in sorted(np.unique(strat_y_np).tolist()):
                c_pos = np.where(strat_y_np == c_id)[0]
                rng_sub.shuffle(c_pos)
                buckets.append(c_pos.tolist())
            picked: list[int] = []
            while len(picked) < args.caa_samples and any(buckets):
                for bkt in buckets:
                    if bkt and len(picked) < args.caa_samples:
                        picked.append(bkt.pop(0))
            picked_arr = np.asarray(sorted(picked), dtype=np.int64)
            caa_sub_x = strat_x[picked_arr]
            caa_sub_y = strat_y_np[picked_arr]
        else:
            caa_sub_x = strat_x
            caa_sub_y = strat_y_np

        x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

        train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
        methods = ["Undefended", "Feature-Masking", "TRADES", "CPGD-AT", "ProtoGuard"]
        report_methods: dict[str, Any] = {}
        step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

        caa_steps = args.caa_steps if args.caa_steps is not None else (5 if args.synthetic else 10)
        caa_ngen = args.caa_ngen if args.caa_ngen is not None else (4 if args.synthetic else 10)
        caa_noff = args.caa_noff if args.caa_noff is not None else (8 if args.synthetic else 20)

        ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "stage1_pilot"
        if not args.synthetic:
            ckpt_dir.mkdir(parents=True, exist_ok=True)

        total_train_sec = 0.0
        total_caa_sec = 0.0
        total_caa_samples = 0

        for method_name in methods:
            print(f"\n=== Training {method_name} (seed={args.seed}, epochs={args.epochs}) ===", flush=True)
            model, train_sec = _train_single_method(
                method_name=method_name,
                train_ds=train_ds,
                norm=norm,
                in_dim=len(spec.feature_names),
                num_classes=num_classes,
                benign_idx=benign_idx,
                class_counts=class_counts,
                spec=spec,
                repair_op=repair_op,
                train_cfg=train_cfg,
                device=device,
                epochs=args.epochs,
                batch_size=train_bs,
                num_workers=num_workers,
                seed=args.seed,
            )
            total_train_sec += train_sec
            if not args.synthetic:
                slug = method_name.lower().replace("-", "_")
                torch.save(model.state_dict(), ckpt_dir / f"{slug}_seed{args.seed}.pt")

            cal_probs = _predict_probs_batched(model, cal_x_benign, device=device, batch_size=eval_bs)
            cal_scores_b = 1.0 - cal_probs[:, benign_idx]
            tau_001, cal_fp_001, n_b_cal = calibrate_threshold(cal_scores_b, target_fpr=0.001)
            tau_010, cal_fp_010, _ = calibrate_threshold(cal_scores_b, target_fpr=0.01)

            test_probs = _predict_probs_batched(model, test_ds.x, device=device, batch_size=eval_bs)
            test_scores = 1.0 - test_probs[:, benign_idx]
            clean_macro_f1 = float(f1_score(test_y_np, np.argmax(test_probs, axis=1), average="macro", zero_division=0))

            test_benign_mask = test_y_np == benign_idx
            test_fp_001 = int((test_scores[test_benign_mask] >= tau_001).sum())
            test_ci_001 = exact_binomial_ci(test_fp_001, int(test_benign_mask.sum()), confidence=0.95)
            test_cluster_ci_001 = (
                cluster_bootstrap_fpr_ci(
                    test_scores[test_benign_mask],
                    test_groups_np[test_benign_mask],
                    tau=tau_001,
                    n_boot=1000,
                    seed=args.seed,
                )
                if test_groups_np is not None
                else None
            )

            # C-PGD on full stratified malicious test set
            cpgd = DirectionAwareCPGD(
                model=model,
                repair_op=repair_op,
                benign_idx=benign_idx,
                steps=15,
                step_size=step_size_vec,
                n_restarts=1,
                objective="margin",
                seed=args.seed,
            )
            full_cpgd_adv = cpgd.attack(strat_x.to(device)).cpu()
            full_cpgd_probs = _predict_probs_batched(model, full_cpgd_adv, device=device, batch_size=eval_bs)
            full_cpgd_scores = 1.0 - full_cpgd_probs[:, benign_idx]
            strat_clean_probs = _predict_probs_batched(model, strat_x, device=device, batch_size=eval_bs)
            strat_clean_scores = 1.0 - strat_clean_probs[:, benign_idx]
            full_strat_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(strat_y_np)}
            cpgd_full_metrics = compute_evasion_metrics(
                strat_y_np, strat_clean_scores, full_cpgd_scores, tau=tau_001, benign_idx=benign_idx, class_weights_pop=full_strat_pop
            )

            x_cpgd_adv = cpgd.attack(caa_sub_x.to(device)).cpu()
            cpgd_probs = _predict_probs_batched(model, x_cpgd_adv, device=device, batch_size=eval_bs)
            cpgd_scores = 1.0 - cpgd_probs[:, benign_idx]

            # CAA on stratified subset
            x_caa_adv_np, caa_sec = run_caa_attack(
                model=model,
                x_mal_phys=caa_sub_x,
                repair_op=repair_op,
                spec=spec,
                benign_idx=benign_idx,
                tau=tau_001,
                x_ref=x_ref_np,
                eps=0.5,
                norm="Linf",
                steps=caa_steps,
                n_gen=caa_ngen,
                n_offsprings=caa_noff,
                n_jobs=1,
                seed=args.seed,
            )
            total_caa_sec += caa_sec
            total_caa_samples += int(caa_sub_x.shape[0])

            caa_probs = _predict_probs_batched(model, torch.from_numpy(x_caa_adv_np), device=device, batch_size=eval_bs)
            caa_scores = 1.0 - caa_probs[:, benign_idx]

            sub_clean_probs = _predict_probs_batched(model, caa_sub_x, device=device, batch_size=eval_bs)
            sub_clean_scores = 1.0 - sub_clean_probs[:, benign_idx]

            # Full test clean DR
            full_clean_eval = compute_evasion_metrics(
                test_y_np, test_scores, test_scores, tau=tau_001, benign_idx=benign_idx
            )
            min_rec = compute_minority_recall(
                test_y_np, test_probs, tau=tau_001, benign_idx=benign_idx, minority_classes=minority_classes
            )

            sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
            caa_metrics = compute_evasion_metrics(
                caa_sub_y, sub_clean_scores, caa_scores, tau=tau_001, benign_idx=benign_idx, class_weights_pop=sub_pop
            )
            cpgd_metrics = compute_evasion_metrics(
                caa_sub_y, sub_clean_scores, cpgd_scores, tau=tau_001, benign_idx=benign_idx, class_weights_pop=sub_pop
            )
            union_metrics = compute_union_evasion(
                caa_sub_y, sub_clean_scores, {"caa": caa_scores, "cpgd": cpgd_scores}, tau=tau_001, benign_idx=benign_idx, class_weights_pop=sub_pop
            )

            report_methods[method_name] = {
                "train_seconds": train_sec,
                "caa_seconds": caa_sec,
                "caa_samples": int(caa_sub_x.shape[0]),
                "tau_0.1pct": tau_001,
                "tau_1pct": tau_010,
                "cal_fp_0.1pct": cal_fp_001,
                "cal_fp_1pct": cal_fp_010,
                "n_b_cal": n_b_cal,
                "clean_macro_f1": clean_macro_f1,
                "test_fpr_0.1pct": test_ci_001,
                "test_cluster_fpr_0.1pct": test_cluster_ci_001,
                "DR_clean_0.1pct": full_clean_eval["DR_clean"],
                "minority_alert_recall": min_rec["minority_alert_recall"],
                "minority_fine_recall": min_rec["minority_fine_recall"],
                "cpgd_full_stratified": cpgd_full_metrics,
                "caa": caa_metrics,
                "cpgd": cpgd_metrics,
                "union": union_metrics,
            }
            print(
                f"[{method_name}] DR_clean={full_clean_eval['DR_clean']:.4f} "
                f"Test_FPR={test_ci_001['fpr']:.5f} MacroF1={clean_macro_f1:.4f} "
                f"CPGD_full_ER_all={cpgd_full_metrics['ER_all']:.4f} "
                f"CAA_ER_all={caa_metrics['ER_all']:.4f} ({caa_sec:.1f}s)",
                flush=True,
            )

        mean_train_sec = total_train_sec / float(len(methods))
        sec_per_caa_sample = total_caa_sec / float(max(1, total_caa_samples))
        # Extrapolate Stage 2: 113 neural trainings (full epochs) + ~2000-sample CAA evals
        est_epoch_scale = float(cfg["training"].get("epochs", 20)) / float(max(1, args.epochs))
        est_stage2_train_hours = (113.0 * mean_train_sec * est_epoch_scale) / 3600.0

        summary = {
            "device": str(device),
            "fp32_enforced": True,
            "synthetic": bool(args.synthetic),
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "split_metadata": split_meta,
            "methods": report_methods,
            "timing_extrapolation": {
                "mean_pilot_train_sec": mean_train_sec,
                "sec_per_caa_sample": sec_per_caa_sample,
                "estimated_stage2_113_train_hours_at_config_epochs": est_stage2_train_hours,
            },
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary["timing_extrapolation"], indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage-1 1-seed pilot benchmark.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "cic2017.yaml"),
        help="Dataset & training YAML config.",
    )
    parser.add_argument("--synthetic", action="store_true", help="Run on generated synthetic data.")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--caa-samples", type=int, default=16, help="Number of malicious samples for CAA pilot.")
    parser.add_argument("--caa-steps", type=int, default=None, help="CAPGD steps inside CAA.")
    parser.add_argument("--caa-ngen", type=int, default=None, help="Moeva2 generations inside CAA.")
    parser.add_argument("--caa-noff", type=int, default=None, help="Moeva2 offsprings inside CAA.")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(PROJECT_ROOT / "results" / "logs" / "stage1_pilot_summary.json"),
        help="Output JSON report path.",
    )
    args = parser.parse_args()
    run_pilot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
