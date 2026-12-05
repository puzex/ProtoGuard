"""AC-TRADES: Non-negative unidirectional constrained adversarial training loss."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import _compute_u_margin


def compute_class_weights(
    class_counts: np.ndarray,
    benign_idx: int,
    gamma: float,
) -> torch.Tensor:
    """Return class weights w with w[benign_idx] = 1.0 and sum_{c in M} n_c * w_c = N_M."""
    counts = np.asarray(class_counts, dtype=np.float64).reshape(-1)
    num_classes = counts.shape[0]
    if not (0 <= benign_idx < num_classes):
        raise ValueError(f"benign_idx={benign_idx} out of range [0, {num_classes})")
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must satisfy 0 <= gamma < 1, got {gamma}")

    weights = np.zeros(num_classes, dtype=np.float64)
    weights[benign_idx] = 1.0

    mal_mask = np.ones(num_classes, dtype=bool)
    mal_mask[benign_idx] = False
    active_mal = mal_mask & (counts > 0)

    if active_mal.any():
        n_m = counts[active_mal]
        total_m = float(n_m.sum())
        if gamma == 0.0:
            a_c = np.ones_like(n_m, dtype=np.float64)
        else:
            log_gamma = np.log(gamma)
            denom = -np.expm1(n_m * log_gamma)
            a_c = (1.0 - gamma) / denom
        norm_factor = float(np.sum((n_m / total_m) * a_c))
        weights[active_mal] = a_c / norm_factor

    return torch.from_numpy(weights.astype(np.float32))


def compute_beta_weights(
    class_counts: np.ndarray,
    benign_idx: int,
    beta0: float = 1.0,
    eta: float = 0.5,
    beta_min: float = 0.5,
    beta_max: float = 4.0,
) -> torch.Tensor:
    """Compute clipped inverse-frequency robust regularization weights beta_c."""
    counts = np.asarray(class_counts, dtype=np.float64).reshape(-1)
    num_classes = counts.shape[0]
    if not (0 <= benign_idx < num_classes):
        raise ValueError(f"benign_idx={benign_idx} out of range [0, {num_classes})")
    if beta_min > beta_max or beta0 < 0.0 or eta < 0.0:
        raise ValueError("Invalid beta hyperparameters")

    betas = np.zeros(num_classes, dtype=np.float64)
    mal_mask = np.ones(num_classes, dtype=bool)
    mal_mask[benign_idx] = False
    active_mal = mal_mask & (counts > 0)

    if active_mal.any():
        n_m = counts[active_mal]
        n_bar = float(n_m.sum()) / float(n_m.shape[0])
        raw = beta0 * np.power(n_bar / n_m, eta)
        betas[active_mal] = np.clip(raw, beta_min, beta_max)

    return torch.from_numpy(betas.astype(np.float32))


def compute_u_margin(logits: torch.Tensor, benign_idx: int) -> torch.Tensor:
    """Compute binary-aggregated log-odds margin u(x) = z_b - logsumexp(z_{c!=b})."""
    return _compute_u_margin(logits, benign_idx)


def compute_malicious_score_from_logits(logits: torch.Tensor, benign_idx: int) -> torch.Tensor:
    """Compute unified alert score S_mal(x) = 1 - p(b|x) = sigmoid(-u(x))."""
    return torch.sigmoid(-compute_u_margin(logits, benign_idx))


def ac_trades_loss(
    model: nn.Module,
    x_phys: torch.Tensor,
    y: torch.Tensor,
    benign_idx: int,
    w_class: torch.Tensor,
    beta_class: torch.Tensor,
    repair_op: Any,
    k1: float,
    k2: float,
    steps: int,
    step_size: float | torch.Tensor,
    budget_cfg: dict[str, Any] | None = None,
    *,
    unidirectional: bool = True,
    suppress_mode: str = "softplus",
    hinge_margin: float = 0.0,
    use_kl: bool = True,
    random_init: bool = True,
    projected_inner: bool = True,
    use_feasible_scale: bool = True,
    return_adv: bool = False,
) -> (
    tuple[torch.Tensor, dict[str, float]]
    | tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor]
):
    """
    内层仅对 y != benign_idx 搜索代理候选 delta_hat (stop-gradient)；
    外层通过 u = z_b - logsumexp(z_{c!=b}) 和 softplus(u) 计算非负抑良性损失。
    """
    if x_phys.dtype != torch.float32:
        raise TypeError(f"ac_trades_loss expects float32 x_phys, got {x_phys.dtype}")
    if suppress_mode not in ("softplus", "hinge", "none"):
        raise ValueError(f"Unsupported suppress_mode: {suppress_mode!r}")

    batch_size = x_phys.shape[0]
    w_dev = w_class.to(device=x_phys.device, dtype=torch.float32)
    beta_dev = beta_class.to(device=x_phys.device, dtype=torch.float32)

    logits_clean = model(x_phys)
    ce_per_sample = F.cross_entropy(logits_clean, y, reduction="none")
    loss_clean = (w_dev[y] * ce_per_sample).mean()

    adv_mask = (y != benign_idx) if unidirectional else torch.ones_like(y, dtype=torch.bool)

    if not adv_mask.any():
        loss_rob = torch.zeros((), dtype=torch.float32, device=x_phys.device)
        zero_metrics = {
            "loss_total": float((loss_clean + loss_rob).detach().item()),
            "loss_clean": float(loss_clean.detach().item()),
            "loss_rob": 0.0,
            "kl_mean": 0.0,
            "suppress_mean": 0.0,
            "mean_q_adv": 0.0,
        }
        if return_adv:
            return (
                loss_clean + loss_rob,
                zero_metrics,
                x_phys.new_empty((0, x_phys.shape[1])),
                adv_mask,
            )
        return loss_clean + loss_rob, zero_metrics

    x_sub = x_phys[adv_mask].detach()
    y_sub = y[adv_mask]
    is_mal_sub = y_sub != benign_idx
    step_t = torch.as_tensor(step_size, dtype=torch.float32, device=x_phys.device)

    was_training = model.training
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            log_p_clean_sub = F.log_softmax(model(x_sub), dim=-1)

        if use_feasible_scale and hasattr(repair_op, "feasible_delta_bounds"):
            lo_d, hi_d, min_step = repair_op.feasible_delta_bounds(x_sub, budget_cfg)
            span = (hi_d - lo_d).clamp(min=0.0)
            step_raw = span * (2.5 / float(max(1, int(steps))))
            step_eff = torch.where(
                span > 0.0,
                torch.maximum(step_raw, torch.minimum(min_step, span)),
                torch.zeros_like(span),
            )
            if random_init and steps > 0:
                is_global = (
                    torch.rand((x_sub.shape[0], 1), device=x_sub.device, dtype=torch.float32) < 0.5
                )
                delta_global = lo_d + torch.rand_like(x_sub) * span
                delta_local_raw = torch.rand_like(x_sub) * torch.minimum(step_t, span)
                delta_local = torch.minimum(torch.maximum(delta_local_raw, lo_d), hi_d)
                delta_init = torch.where(is_global, delta_global, delta_local)
            else:
                delta_init = torch.zeros_like(x_sub)
        else:
            step_eff = step_t
            if random_init and steps > 0:
                delta_init = torch.rand_like(x_sub) * step_t
            else:
                delta_init = torch.zeros_like(x_sub)

        if projected_inner:
            with torch.no_grad():
                x_cand = repair_op.repair(x_sub, delta_init, budget_cfg)

            for _ in range(int(steps)):
                x_var = x_cand.detach().requires_grad_(True)
                logits_cand = model(x_var)
                log_p_cand = F.log_softmax(logits_cand, dim=-1)

                kl_in = F.kl_div(
                    log_p_cand, log_p_clean_sub, reduction="none", log_target=True
                ).sum(dim=-1)
                u_cand = compute_u_margin(logits_cand, benign_idx)
                log_q_cand = -F.softplus(-u_cand)

                obj = kl_in if use_kl else torch.zeros_like(kl_in)
                if k1 != 0.0:
                    obj = obj + torch.where(
                        is_mal_sub,
                        float(k1) * log_q_cand,
                        torch.zeros_like(log_q_cand),
                    )

                grad = torch.autograd.grad(obj.sum(), x_var, only_inputs=True)[0]
                with torch.no_grad():
                    delta_next = (x_cand - x_sub) + step_eff * grad.sign()
                    x_cand = repair_op.repair(x_sub, delta_next, budget_cfg)

            x_adv_sub = x_cand.detach()
        else:
            x_init = repair_op.repair(x_sub, delta_init, budget_cfg)
            delta = (x_init - x_sub).detach()

            for _ in range(int(steps)):
                delta.requires_grad_(True)
                x_cand = repair_op.repair(x_sub, delta, budget_cfg)
                logits_cand = model(x_cand)
                log_p_cand = F.log_softmax(logits_cand, dim=-1)

                kl_in = F.kl_div(
                    log_p_cand, log_p_clean_sub, reduction="none", log_target=True
                ).sum(dim=-1)
                u_cand = compute_u_margin(logits_cand, benign_idx)
                log_q_cand = -F.softplus(-u_cand)

                obj = kl_in if use_kl else torch.zeros_like(kl_in)
                if k1 != 0.0:
                    obj = obj + torch.where(
                        is_mal_sub,
                        float(k1) * log_q_cand,
                        torch.zeros_like(log_q_cand),
                    )

                grad = torch.autograd.grad(obj.sum(), delta, only_inputs=True)[0]
                with torch.no_grad():
                    delta_next = delta.detach() + step_eff * grad.sign()
                    x_next = repair_op.repair(x_sub, delta_next, budget_cfg)
                    delta = (x_next - x_sub).detach()

            with torch.no_grad():
                x_adv_sub = repair_op.repair(x_sub, delta, budget_cfg).detach()
    finally:
        for p, req in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(req)
        model.train(was_training)

    logits_adv = model(x_adv_sub)
    log_p_adv = F.log_softmax(logits_adv, dim=-1)
    log_p_clean_detached = F.log_softmax(logits_clean[adv_mask], dim=-1)

    if use_kl:
        kl_outer = F.kl_div(
            log_p_adv, log_p_clean_detached, reduction="none", log_target=True
        ).sum(dim=-1)
    else:
        kl_outer = torch.zeros(x_sub.shape[0], dtype=torch.float32, device=x_phys.device)

    u_adv = compute_u_margin(logits_adv, benign_idx)
    if suppress_mode == "softplus":
        h_raw = F.softplus(u_adv)
    elif suppress_mode == "hinge":
        h_raw = F.relu(u_adv + float(hinge_margin))
    else:
        h_raw = torch.zeros_like(u_adv)

    h_adv = torch.where(is_mal_sub, h_raw, torch.zeros_like(h_raw))
    rob_sub = beta_dev[y_sub] * (kl_outer + float(k2) * h_adv)

    rob_per_sample = torch.zeros(batch_size, dtype=torch.float32, device=x_phys.device)
    rob_per_sample[adv_mask] = rob_sub
    loss_rob = rob_per_sample.mean()
    loss_total = loss_clean + loss_rob

    with torch.no_grad():
        q_adv = torch.sigmoid(u_adv)
        metrics = {
            "loss_total": float(loss_total.detach().item()),
            "loss_clean": float(loss_clean.detach().item()),
            "loss_rob": float(loss_rob.detach().item()),
            "kl_mean": float(kl_outer.mean().item()),
            "suppress_mean": float(h_adv.mean().item()),
            "mean_q_adv": float(q_adv.mean().item()),
        }

    if return_adv:
        return loss_total, metrics, x_adv_sub, adv_mask
    return loss_total, metrics
