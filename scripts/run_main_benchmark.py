"""Unified resumable Main Benchmark runner (Table 4) for CIC-IDS2017 and UNSW-NB15."""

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
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_caa_attack, run_moeva2_attack
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.eval.calibration import (
    calibrate_threshold,
    calibrate_threshold_for_target_dr,
    cluster_bootstrap_fpr_ci,
    exact_binomial_ci,
)
from src.eval.metrics import (
    compute_evasion_metrics,
    compute_minority_recall,
    compute_union_evasion,
)
from src.eval.stats import paired_wilcoxon_report
from src.losses.ac_trades import ac_trades_loss, compute_beta_weights, compute_class_weights
from src.losses.cfa import CFAClassState, EMAWeightAverager, cfa_loss
from src.models.backbones import ResNet1D
from src.models.dae import DAENIDSClassifier, DenoisingAutoencoder, pretrain_dae
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed

ALL_METHODS = [
    "Undefended",
    "DAE",
    "TRADES",
    "CPGD-AT",
    "CFA",
    "Feature-Masking",
    "LightGBM-Adv",
    "ProtoGuard",
]


class MaskedNIDSWrapper(nn.Module):
    """Feature-Masking baseline zeroing non-frozen features before physical-space backbone."""

    def __init__(self, inner_model: nn.Module, keep_mask: torch.Tensor) -> None:
        super().__init__()
        self.inner_model = inner_model
        self.register_buffer("keep_mask", keep_mask.reshape(1, -1).to(dtype=torch.float32))

    def forward(self, x_phys: torch.Tensor) -> torch.Tensor:
        return self.inner_model(x_phys * self.keep_mask.to(device=x_phys.device))


def _unconstrained_trades_loss(
    model: nn.Module,
    x_phys: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    eps_norm: float = 0.25,
    steps: int = 5,
    beta: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits_clean = model(x_phys)
    loss_clean = F.cross_entropy(logits_clean, y)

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
            log_p_clean = F.log_softmax(model(x_phys), dim=-1)
        delta = (torch.rand_like(x_phys) * 2.0 - 1.0) * eps_phys
        for _ in range(int(steps)):
            delta.requires_grad_(True)
            log_p_adv = F.log_softmax(model(x_phys + delta), dim=-1)
            kl = F.kl_div(log_p_adv, log_p_clean, reduction="sum", log_target=True)
            grad = torch.autograd.grad(kl, delta, only_inputs=True)[0]
            with torch.no_grad():
                delta_cand = delta.detach() + step_phys * grad.sign()
                delta = torch.minimum(torch.maximum(delta_cand, -eps_phys), eps_phys)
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
    return loss_total, {"loss_total": float(loss_total.detach().item())}


@torch.no_grad()
def _predict_probs_batched(
    model: Any,
    x_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    if isinstance(model, LightGBMAdvClassifier):
        return model.predict_proba(x_cpu)
    model.eval()
    probs_list: list[np.ndarray] = []
    for start in range(0, x_cpu.shape[0], batch_size):
        xb = x_cpu[start : start + batch_size].to(device=device, dtype=torch.float32)
        logits = model(xb)
        probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        probs_list.append(probs)
    return np.concatenate(probs_list, axis=0)


def _build_neural_architecture(
    method_name: str,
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
    if method_name == "Feature-Masking":
        keep_mask = torch.zeros(in_dim, dtype=torch.float32)
        keep_mask[spec.feature_masking_keep_indices()] = 1.0
        return MaskedNIDSWrapper(base, keep_mask)
    if method_name == "DAE":
        dae = DenoisingAutoencoder(in_dim=in_dim, hidden_dim=128, latent_dim=64, dropout=0.1)
        return DAENIDSClassifier(dae=dae, backbone=base)
    return base


def _train_method(
    method_name: str,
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
    max_threads: int,
    seed: int,
) -> tuple[Any, float]:
    set_global_seed(seed)

    if method_name == "LightGBM-Adv":
        t0 = time.perf_counter()
        cpu_rep = build_repair_operator(spec, compile_cuda=False)
        clf = LightGBMAdvClassifier(num_classes=num_classes, benign_idx=benign_idx).fit(
            train_ds.x.numpy(),
            train_ds.y.numpy(),
            repair_op=cpu_rep,
            seed=seed,
            n_jobs=min(8, max_threads),
            adv_augment_max=50_000,
            n_candidates=4,
        )
        return clf, float(time.perf_counter() - t0)

    epochs = int(train_cfg.get("epochs", 15))
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    inner_steps = int(train_cfg.get("inner_steps", 5))
    use_feasible_scale = bool(train_cfg.get("use_feasible_scale", True))

    model = _build_neural_architecture(method_name, norm, spec, num_classes, train_cfg).to(device)
    loader = create_dataloader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if method_name == "DAE":
        assert isinstance(model, DAENIDSClassifier)
        mse = pretrain_dae(model.dae, norm, loader, device=device, epochs=5, lr=lr)
        print(f"[DAE seed={seed}] pretrain_mse={mse:.4f}", flush=True)
        train_params = [p for p in model.backbone.parameters() if p.requires_grad]
    else:
        train_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(train_params, lr=lr, weight_decay=wd)
    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=float(train_cfg.get("eta_min", 1e-5)),
        )
        if sched_name == "cosine"
        else None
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

    cfa_state = (
        CFAClassState(num_classes=num_classes, class_counts=class_counts, base_eps=0.25, tau_margin=0.5)
        if method_name == "CFA"
        else None
    )
    ema = EMAWeightAverager(model, decay=0.995) if method_name == "CFA" else None

    for epoch_idx in range(epochs):
        model.train()
        if method_name == "DAE":
            model.dae.eval()
        ep_t0 = time.perf_counter()
        running_loss = 0.0
        n_batches = 0

        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if method_name in ("Undefended", "Feature-Masking", "DAE"):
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
            elif method_name == "CFA":
                assert cfa_state is not None
                loss, _ = cfa_loss(
                    model=model,
                    x_phys=xb,
                    y=yb,
                    scale=norm.scale,
                    cfa_state=cfa_state,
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
                raise ValueError(f"Unknown method: {method_name}")

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {method_name} seed={seed}: {loss}")
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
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

    if ema is not None:
        ema.apply_to(model)
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    return model.eval(), float(train_sec)


def _select_caa_subset(
    strat_x: torch.Tensor,
    strat_y: np.ndarray,
    max_per_class: int,
    seed: int = 2025,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    chosen_rel: list[np.ndarray] = []
    for c_id in sorted(int(c) for c in np.unique(strat_y)):
        c_pos = np.where(strat_y == c_id)[0]
        if max_per_class > 0 and c_pos.shape[0] > max_per_class:
            chosen_rel.append(rng.choice(c_pos, size=max_per_class, replace=False))
        else:
            chosen_rel.append(c_pos)
    rel_idx = np.sort(np.concatenate(chosen_rel)).astype(np.int64)
    return strat_x[rel_idx], strat_y[rel_idx], rel_idx


def _evaluate_model(
    method_name: str,
    model: Any,
    train_sec: float,
    spec: FDDAGSpec,
    repair_op: Any,
    norm: FixedAffineNorm,
    cal_x_benign: torch.Tensor,
    val_x_mal: torch.Tensor,
    test_ds: ParquetFlowDataset,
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
    caa_n_jobs: int,
    moeva_n_jobs: int,
    attack_both_fpr: bool,
    seed: int,
) -> dict[str, Any]:
    cal_probs = _predict_probs_batched(model, cal_x_benign, device=device, batch_size=eval_bs)
    cal_scores_b = 1.0 - cal_probs[:, benign_idx]
    tau_001, cal_fp_001, n_b_cal = calibrate_threshold(cal_scores_b, target_fpr=0.001)
    tau_010, cal_fp_010, _ = calibrate_threshold(cal_scores_b, target_fpr=0.01)

    # Fixed-DR thresholds from Val malicious scores -> Test FPR
    val_mal_probs = _predict_probs_batched(model, val_x_mal, device=device, batch_size=eval_bs)
    val_mal_scores = 1.0 - val_mal_probs[:, benign_idx]
    tau_dr95, _, _ = calibrate_threshold_for_target_dr(val_mal_scores, target_dr=0.95)
    tau_dr99, _, _ = calibrate_threshold_for_target_dr(val_mal_scores, target_dr=0.99)

    test_y_np = test_ds.y.numpy()
    test_groups_np = test_ds.group_ids
    test_probs = _predict_probs_batched(model, test_ds.x, device=device, batch_size=eval_bs)
    test_scores = 1.0 - test_probs[:, benign_idx]
    clean_macro_f1 = float(
        f1_score(test_y_np, np.argmax(test_probs, axis=1), average="macro", zero_division=0)
    )

    test_b_mask = test_y_np == benign_idx
    test_b_scores = test_scores[test_b_mask]
    n_b_test = int(test_b_mask.sum())

    fpr_ci_001 = exact_binomial_ci(int((test_b_scores >= tau_001).sum()), n_b_test, confidence=0.95)
    fpr_ci_010 = exact_binomial_ci(int((test_b_scores >= tau_010).sum()), n_b_test, confidence=0.95)
    cluster_ci_001 = (
        cluster_bootstrap_fpr_ci(
            test_b_scores, test_groups_np[test_b_mask], tau=tau_001, n_boot=1000, seed=seed
        )
        if test_groups_np is not None
        else None
    )

    fixed_dr95_fpr = exact_binomial_ci(int((test_b_scores >= tau_dr95).sum()), n_b_test, confidence=0.95)
    fixed_dr99_fpr = exact_binomial_ci(int((test_b_scores >= tau_dr99).sum()), n_b_test, confidence=0.95)

    clean_001 = compute_evasion_metrics(test_y_np, test_scores, test_scores, tau=tau_001, benign_idx=benign_idx)
    clean_010 = compute_evasion_metrics(test_y_np, test_scores, test_scores, tau=tau_010, benign_idx=benign_idx)
    min_rec_001 = compute_minority_recall(
        test_y_np, test_probs, tau=tau_001, benign_idx=benign_idx, minority_classes=minority_classes
    )
    min_rec_010 = compute_minority_recall(
        test_y_np, test_probs, tau=tau_010, benign_idx=benign_idx, minority_classes=minority_classes
    )

    strat_clean_probs = _predict_probs_batched(model, strat_x, device=device, batch_size=eval_bs)
    strat_clean_scores = 1.0 - strat_clean_probs[:, benign_idx]
    caa_clean_scores = strat_clean_scores[caa_in_strat_idx]
    full_strat_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(strat_y)}
    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}

    is_tree = method_name == "LightGBM-Adv"
    cpu_rep = build_repair_operator(spec, compile_cuda=False)

    if not is_tree:
        step_size_vec = float(step_size_scale) * norm.scale.to(device)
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
        cpgd_adv = cpgd.attack(strat_x.to(device)).cpu()
        cpgd_probs = _predict_probs_batched(model, cpgd_adv, device=device, batch_size=eval_bs)
        cpgd_scores = 1.0 - cpgd_probs[:, benign_idx]
        cpgd_full_001 = compute_evasion_metrics(
            strat_y, strat_clean_scores, cpgd_scores, tau=tau_001, benign_idx=benign_idx, class_weights_pop=full_strat_pop
        )
        cpgd_full_010 = compute_evasion_metrics(
            strat_y, strat_clean_scores, cpgd_scores, tau=tau_010, benign_idx=benign_idx, class_weights_pop=full_strat_pop
        )
        cpgd_sub_scores = cpgd_scores[caa_in_strat_idx]
        cpgd_sub_001 = compute_evasion_metrics(
            caa_sub_y, caa_clean_scores, cpgd_sub_scores, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
        )
        cpgd_sub_010 = compute_evasion_metrics(
            caa_sub_y, caa_clean_scores, cpgd_sub_scores, tau=tau_010, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
        )

        x_caa_001, caa_sec_001 = run_caa_attack(
            model=model,
            x_mal_phys=caa_sub_x,
            repair_op=cpu_rep,
            spec=spec,
            benign_idx=benign_idx,
            tau=tau_001,
            x_ref=x_ref_np,
            eps=0.5,
            norm="Linf",
            steps=10,
            n_gen=10,
            n_offsprings=20,
            n_jobs=caa_n_jobs,
            seed=seed,
        )
        caa_probs_001 = _predict_probs_batched(
            model, torch.from_numpy(x_caa_001), device=device, batch_size=eval_bs
        )
        caa_scores_001 = 1.0 - caa_probs_001[:, benign_idx]
        caa_001 = compute_evasion_metrics(
            caa_sub_y, caa_clean_scores, caa_scores_001, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
        )
        union_001 = compute_union_evasion(
            caa_sub_y,
            caa_clean_scores,
            {"caa": caa_scores_001, "cpgd": cpgd_sub_scores},
            tau=tau_001,
            benign_idx=benign_idx,
            class_weights_pop=caa_sub_pop,
        )

        if attack_both_fpr:
            x_caa_010, caa_sec_010 = run_caa_attack(
                model=model,
                x_mal_phys=caa_sub_x,
                repair_op=cpu_rep,
                spec=spec,
                benign_idx=benign_idx,
                tau=tau_010,
                x_ref=x_ref_np,
                eps=0.5,
                norm="Linf",
                steps=10,
                n_gen=10,
                n_offsprings=20,
                n_jobs=caa_n_jobs,
                seed=seed,
            )
            caa_probs_010 = _predict_probs_batched(
                model, torch.from_numpy(x_caa_010), device=device, batch_size=eval_bs
            )
            caa_scores_010 = 1.0 - caa_probs_010[:, benign_idx]
        else:
            caa_sec_010 = 0.0
            caa_scores_010 = caa_scores_001

        caa_010 = compute_evasion_metrics(
            caa_sub_y, caa_clean_scores, caa_scores_010, tau=tau_010, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
        )
        union_010 = compute_union_evasion(
            caa_sub_y,
            caa_clean_scores,
            {"caa": caa_scores_010, "cpgd": cpgd_sub_scores},
            tau=tau_010,
            benign_idx=benign_idx,
            class_weights_pop=caa_sub_pop,
        )
    else:
        cpgd_full_001 = cpgd_full_010 = cpgd_sub_001 = cpgd_sub_010 = None
        caa_001 = caa_010 = union_001 = union_010 = None
        caa_sec_001 = caa_sec_010 = 0.0

    # Score-based Black-Box MoEvA2 (both neural and LightGBM-Adv)
    x_mov_001, mov_sec_001 = run_moeva2_attack(
        model=model,
        x_mal_phys=caa_sub_x,
        repair_op=cpu_rep,
        spec=spec,
        benign_idx=benign_idx,
        tau=tau_001,
        x_ref=x_ref_np,
        norm="Linf",
        n_gen=10,
        n_pop=20,
        n_offsprings=20,
        n_jobs=moeva_n_jobs,
        seed=seed,
    )
    mov_probs_001 = _predict_probs_batched(
        model, torch.from_numpy(x_mov_001), device=device, batch_size=eval_bs
    )
    mov_scores_001 = 1.0 - mov_probs_001[:, benign_idx]
    mov_001 = compute_evasion_metrics(
        caa_sub_y, caa_clean_scores, mov_scores_001, tau=tau_001, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
    )

    if attack_both_fpr:
        x_mov_010, mov_sec_010 = run_moeva2_attack(
            model=model,
            x_mal_phys=caa_sub_x,
            repair_op=cpu_rep,
            spec=spec,
            benign_idx=benign_idx,
            tau=tau_010,
            x_ref=x_ref_np,
            norm="Linf",
            n_gen=10,
            n_pop=20,
            n_offsprings=20,
            n_jobs=moeva_n_jobs,
            seed=seed,
        )
        mov_probs_010 = _predict_probs_batched(
            model, torch.from_numpy(x_mov_010), device=device, batch_size=eval_bs
        )
        mov_scores_010 = 1.0 - mov_probs_010[:, benign_idx]
    else:
        mov_sec_010 = 0.0
        mov_scores_010 = mov_scores_001

    mov_010 = compute_evasion_metrics(
        caa_sub_y, caa_clean_scores, mov_scores_010, tau=tau_010, benign_idx=benign_idx, class_weights_pop=caa_sub_pop
    )

    return {
        "method": method_name,
        "seed": int(seed),
        "train_seconds": float(train_sec),
        "caa_seconds_0.1pct": float(caa_sec_001),
        "caa_seconds_1pct": float(caa_sec_010),
        "moeva2_seconds_0.1pct": float(mov_sec_001),
        "moeva2_seconds_1pct": float(mov_sec_010),
        "attack_both_fpr_dedicated": bool(attack_both_fpr),
        "clean_macro_f1": clean_macro_f1,
        "n_b_cal": int(n_b_cal),
        "tau_0.1pct": float(tau_001),
        "cal_fp_0.1pct": int(cal_fp_001),
        "tau_1pct": float(tau_010),
        "cal_fp_1pct": int(cal_fp_010),
        "fixed_dr95_test_fpr": fixed_dr95_fpr,
        "fixed_dr99_test_fpr": fixed_dr99_fpr,
        "fpr_0.1pct": {
            "test_fpr_ci": fpr_ci_001,
            "test_cluster_fpr_ci": cluster_ci_001,
            "DR_clean": clean_001["DR_clean"],
            "minority_alert_recall": min_rec_001["minority_alert_recall"],
            "minority_fine_recall": min_rec_001["minority_fine_recall"],
            "cpgd_full": cpgd_full_001,
            "cpgd_sub": cpgd_sub_001,
            "caa": caa_001,
            "union": union_001,
            "moeva2_score_bb": mov_001,
        },
        "fpr_1pct": {
            "test_fpr_ci": fpr_ci_010,
            "DR_clean": clean_010["DR_clean"],
            "minority_alert_recall": min_rec_010["minority_alert_recall"],
            "minority_fine_recall": min_rec_010["minority_fine_recall"],
            "cpgd_full": cpgd_full_010,
            "cpgd_sub": cpgd_sub_010,
            "caa": caa_010,
            "union": union_010,
            "moeva2_score_bb": mov_010,
        },
    }


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=ddof))}


def _summarize_all(
    dataset: str,
    methods: list[str],
    seeds: list[int],
    records: dict[str, dict[int, dict[str, Any]]],
    caa_sub_n: int,
    strat_n: int,
) -> dict[str, Any]:
    summary_methods: dict[str, Any] = {}
    for m in methods:
        recs = [records[m][s] for s in seeds if s in records.get(m, {})]
        if not recs:
            continue
        is_tree = m == "LightGBM-Adv"
        agg_001: dict[str, Any] = {
            "clean_macro_f1": _mean_std([r["clean_macro_f1"] for r in recs]),
            "test_fpr": _mean_std([r["fpr_0.1pct"]["test_fpr_ci"]["fpr"] for r in recs]),
            "DR_clean": _mean_std([r["fpr_0.1pct"]["DR_clean"] for r in recs]),
            "minority_alert_recall": _mean_std([r["fpr_0.1pct"]["minority_alert_recall"] for r in recs]),
            "minority_fine_recall": _mean_std([r["fpr_0.1pct"]["minority_fine_recall"] for r in recs]),
            "moeva2_er_all": _mean_std([r["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for r in recs]),
            "moeva2_er_all_micro_pop": _mean_std(
                [r["fpr_0.1pct"]["moeva2_score_bb"]["ER_all_micro_pop"] for r in recs]
            ),
            "fixed_dr95_test_fpr": _mean_std([r["fixed_dr95_test_fpr"]["fpr"] for r in recs]),
            "fixed_dr99_test_fpr": _mean_std([r["fixed_dr99_test_fpr"]["fpr"] for r in recs]),
        }
        if not is_tree:
            agg_001["cpgd_full_er_all"] = _mean_std([r["fpr_0.1pct"]["cpgd_full"]["ER_all"] for r in recs])
            agg_001["cpgd_full_er_all_micro_pop"] = _mean_std(
                [r["fpr_0.1pct"]["cpgd_full"]["ER_all_micro_pop"] for r in recs]
            )
            agg_001["caa_er_all"] = _mean_std([r["fpr_0.1pct"]["caa"]["ER_all"] for r in recs])
            agg_001["caa_er_all_micro_pop"] = _mean_std(
                [r["fpr_0.1pct"]["caa"]["ER_all_micro_pop"] for r in recs]
            )
            agg_001["caa_er_all_macro_pop"] = _mean_std(
                [r["fpr_0.1pct"]["caa"]["ER_all_macro_pop"] for r in recs]
            )
            agg_001["union_er_all"] = _mean_std([r["fpr_0.1pct"]["union"]["ER_all"] for r in recs])
            agg_001["union_er_all_micro_pop"] = _mean_std(
                [r["fpr_0.1pct"]["union"]["ER_all_micro_pop"] for r in recs]
            )

        agg_010: dict[str, Any] = {
            "test_fpr": _mean_std([r["fpr_1pct"]["test_fpr_ci"]["fpr"] for r in recs]),
            "DR_clean": _mean_std([r["fpr_1pct"]["DR_clean"] for r in recs]),
            "minority_alert_recall": _mean_std([r["fpr_1pct"]["minority_alert_recall"] for r in recs]),
            "minority_fine_recall": _mean_std([r["fpr_1pct"]["minority_fine_recall"] for r in recs]),
            "moeva2_er_all": _mean_std([r["fpr_1pct"]["moeva2_score_bb"]["ER_all"] for r in recs]),
        }
        if not is_tree:
            agg_010["cpgd_full_er_all"] = _mean_std([r["fpr_1pct"]["cpgd_full"]["ER_all"] for r in recs])
            agg_010["caa_er_all"] = _mean_std([r["fpr_1pct"]["caa"]["ER_all"] for r in recs])
            agg_010["union_er_all"] = _mean_std([r["fpr_1pct"]["union"]["ER_all"] for r in recs])

        summary_methods[m] = {
            "n_seeds": len(recs),
            "train_seconds_mean": float(np.nanmean([r["train_seconds"] for r in recs])),
            "fpr_0.1pct": agg_001,
            "fpr_1pct": agg_010,
        }

    # Paired descriptive / Wilcoxon (only tested when n >= 8) vs ProtoGuard
    paired_vs_protoguard: dict[str, Any] = {}
    if "ProtoGuard" in records:
        pg_seeds = sorted(s for s in seeds if s in records["ProtoGuard"])
        for m in methods:
            if m == "ProtoGuard" or m not in records:
                continue
            common = [s for s in pg_seeds if s in records[m]]
            if not common:
                continue
            entry: dict[str, Any] = {
                "DR_clean_0.1pct": paired_wilcoxon_report(
                    [records[m][s]["fpr_0.1pct"]["DR_clean"] for s in common],
                    [records["ProtoGuard"][s]["fpr_0.1pct"]["DR_clean"] for s in common],
                    min_n_for_test=8,
                ),
                "MoEvA2_ER_all_0.1pct": paired_wilcoxon_report(
                    [records[m][s]["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for s in common],
                    [records["ProtoGuard"][s]["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"] for s in common],
                    min_n_for_test=8,
                ),
            }
            if m != "LightGBM-Adv":
                entry["CAA_ER_all_0.1pct"] = paired_wilcoxon_report(
                    [records[m][s]["fpr_0.1pct"]["caa"]["ER_all"] for s in common],
                    [records["ProtoGuard"][s]["fpr_0.1pct"]["caa"]["ER_all"] for s in common],
                    min_n_for_test=8,
                )
            paired_vs_protoguard[m] = entry

    return {
        "dataset": dataset,
        "seeds": seeds,
        "caa_sub_samples": int(caa_sub_n),
        "cpgd_full_stratified_samples": int(strat_n),
        "methods": summary_methods,
        "paired_vs_protoguard": paired_vs_protoguard,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run main benchmark (Table 4) across 8 methods.")
    parser.add_argument("--dataset", choices=["cic2017", "unsw_nb15"], required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--caa-max-per-class", type=int, default=100)
    parser.add_argument("--caa-n-jobs", type=int, default=6)
    parser.add_argument("--moeva-n-jobs", type=int, default=6)
    parser.add_argument("--attack-both-fpr", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--out-summary", type=str, default=None)
    args = parser.parse_args()

    cfg_path = (
        Path(args.config)
        if args.config is not None
        else PROJECT_ROOT / "configs" / f"{args.dataset}.yaml"
    )
    with cfg_path.open("r", encoding="utf-8") as handle:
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
    seeds = (
        [int(s) for s in args.seeds]
        if args.seeds is not None
        else [int(s) for s in cfg["evaluation"]["seeds_main"]]
    )

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / f"main_{args.dataset}"
    log_dir = PROJECT_ROOT / "results" / "logs" / f"main_{args.dataset}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Known train seconds from Task 2.1 gate for preserved CIC-2017 ProtoGuard seeds
    preserved_times = (
        {("ProtoGuard", 42): 855.56, ("ProtoGuard", 43): 930.67, ("ProtoGuard", 44): 890.17}
        if args.dataset == "cic2017"
        else {}
    )

    all_records: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in args.methods}

    for seed in seeds:
        for method_name in args.methods:
            slug = method_name.lower().replace("-", "_")
            is_tree = method_name == "LightGBM-Adv"
            ckpt_path = ckpt_dir / (f"{slug}_seed{seed}.joblib" if is_tree else f"{slug}_seed{seed}.pt")
            json_path = log_dir / f"{slug}_seed{seed}.json"

            if args.resume and json_path.exists():
                with json_path.open("r", encoding="utf-8") as handle:
                    rec = json.load(handle)
                all_records[method_name][seed] = rec
                print(f"[RESUME-SKIP] {method_name} seed={seed} loaded from {json_path.name}", flush=True)
                continue

            if args.resume and ckpt_path.exists():
                if is_tree:
                    model: Any = LightGBMAdvClassifier.load(ckpt_path)
                else:
                    model = _build_neural_architecture(
                        method_name, norm, spec, num_classes, train_cfg
                    ).to(device)
                    state = torch.load(ckpt_path, map_location=device, weights_only=True)
                    model.load_state_dict(state)
                    model.eval()
                train_sec = preserved_times.get((method_name, seed), float("nan"))
                print(f"[RESUME-CKPT] {method_name} seed={seed} loaded {ckpt_path.name}", flush=True)
            else:
                print(f"\n=== [{args.dataset}] Training {method_name} seed={seed} ===", flush=True)
                model, train_sec = _train_method(
                    method_name=method_name,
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
                    max_threads=max_threads,
                    seed=seed,
                )
                if is_tree:
                    model.save(ckpt_path)
                else:
                    torch.save(model.state_dict(), ckpt_path)

            rec = _evaluate_model(
                method_name=method_name,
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
                step_size_scale=float(train_cfg.get("step_size_scale", 0.25)),
                caa_n_jobs=args.caa_n_jobs,
                moeva_n_jobs=args.moeva_n_jobs,
                attack_both_fpr=args.attack_both_fpr,
                seed=seed,
            )
            with json_path.open("w", encoding="utf-8") as handle:
                json.dump(rec, handle, indent=2)
            all_records[method_name][seed] = rec

            p001 = rec["fpr_0.1pct"]
            caa_str = f"{p001['caa']['ER_all']:.4f}" if p001["caa"] is not None else "N/A"
            cpgd_str = f"{p001['cpgd_full']['ER_all']:.4f}" if p001["cpgd_full"] is not None else "N/A"
            union_str = f"{p001['union']['ER_all']:.4f}" if p001["union"] is not None else "N/A"
            print(
                f"[{method_name} seed={seed}] F1={rec['clean_macro_f1']:.4f} "
                f"FPR={p001['test_fpr_ci']['fpr']:.5f} DR={p001['DR_clean']:.4f} "
                f"MinA/F={p001['minority_alert_recall']:.4f}/{p001['minority_fine_recall']:.4f} "
                f"CAA={caa_str} CPGD={cpgd_str} Union={union_str} "
                f"MoEvA2={p001['moeva2_score_bb']['ER_all']:.4f}",
                flush=True,
            )

    summary = _summarize_all(
        dataset=args.dataset,
        methods=args.methods,
        seeds=seeds,
        records=all_records,
        caa_sub_n=int(caa_sub_x.shape[0]),
        strat_n=int(strat_x.shape[0]),
    )
    out_summary = (
        Path(args.out_summary)
        if args.out_summary is not None
        else PROJECT_ROOT / "results" / "logs" / f"main_{args.dataset}_summary.json"
    )
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"\nSaved summary to {out_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
