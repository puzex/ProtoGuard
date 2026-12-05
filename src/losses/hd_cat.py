"""Hierarchical Decoupled Constrained Adversarial Training (HD-CAT) loss, EMA, and inner search."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import _compute_u_margin


class HDCATLoss(nn.Module):
    """
    Hierarchical Decoupled Constrained Adversarial Training (HD-CAT) Loss:
    - Decouples binary evasion margin u(x) = z_b(x) - logsumexp_{j in M} z_j(x) from malicious-subspace classification.
    - Guarantees dominant malicious classes receive >= 1.0 full anti-evasion weight.
    - Applies Logit Adjustment strictly inside malicious subspace M without distorting the benign boundary.
    """

    def __init__(
        self,
        benign_idx: int,
        mal_class_counts: torch.Tensor,
        tau_la: float = 0.75,
        eta: float = 0.25,
        lambda_fine: float = 0.5,
        global_la: bool = False,
    ) -> None:
        super().__init__()
        self.benign_idx = int(benign_idx)
        self.tau_la = float(tau_la)
        self.eta = float(eta)
        self.lambda_fine = float(lambda_fine)
        self.global_la = bool(global_la)

        num_classes = int(len(mal_class_counts))
        self.mal_indices = [c for c in range(num_classes) if c != self.benign_idx]
        all_counts = mal_class_counts.to(dtype=torch.float32)
        mal_counts = all_counts[self.mal_indices]

        # Global C-class prior log-probabilities (used only when global_la=True for decoupling ablation)
        all_priors = all_counts / all_counts.sum().clamp(min=1.0)
        self.register_buffer("log_all_priors", torch.log(all_priors.clamp(min=1e-12)))

        # Floor-bounded binary anti-evasion weights: clip(1 + eta * log(n_bar / n_c), 1.0, 2.0)
        n_bar = mal_counts.mean()
        raw_w = 1.0 + self.eta * torch.log(n_bar / mal_counts.clamp(min=1.0))
        omega_mal = torch.clamp(raw_w, min=1.0, max=2.0)

        full_omega = torch.ones(num_classes, dtype=torch.float32)
        for idx, c in enumerate(self.mal_indices):
            full_omega[c] = omega_mal[idx]
        self.register_buffer("omega", full_omega)

        # Malicious-subspace prior log-probabilities for Logit Adjustment
        mal_priors = mal_counts / mal_counts.sum().clamp(min=1.0)
        self.register_buffer("log_mal_priors", torch.log(mal_priors.clamp(min=1e-12)))

        class_to_local = torch.full((num_classes,), -1, dtype=torch.long)
        for local_i, c in enumerate(self.mal_indices):
            class_to_local[c] = local_i
        self.register_buffer("class_to_local", class_to_local)

    def compute_evasion_margin(self, logits: torch.Tensor) -> torch.Tensor:
        """u(x) = z_b(x) - logsumexp_{j in M} z_j(x); higher u(x) => more benign."""
        return _compute_u_margin(logits, self.benign_idx)

    def mal_subspace_ce_loss(self, logits: torch.Tensor, y_mal: torch.Tensor) -> torch.Tensor:
        """Unadjusted cross-entropy restricted strictly to malicious classes M."""
        z_mal = logits[:, self.mal_indices]
        local_targets = self.class_to_local[y_mal]
        return F.cross_entropy(z_mal, local_targets, reduction="none")

    def mal_subspace_la_loss(self, logits: torch.Tensor, y_mal: torch.Tensor) -> torch.Tensor:
        """Logit-adjusted cross-entropy restricted strictly to malicious classes M."""
        z_mal = logits[:, self.mal_indices]
        adjusted_z_mal = z_mal + self.tau_la * self.log_mal_priors.unsqueeze(0)
        local_targets = self.class_to_local[y_mal]
        return F.cross_entropy(adjusted_z_mal, local_targets, reduction="none")

    def forward(
        self,
        logits_clean: torch.Tensor,
        logits_adv: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        is_benign = targets == self.benign_idx
        is_mal = ~is_benign
        loss = torch.zeros_like(targets, dtype=logits_clean.dtype)

        if self.global_la:
            shift = self.tau_la * self.log_all_priors.unsqueeze(0)
            logits_clean_eff = logits_clean + shift
            logits_adv_eff = logits_adv + shift
        else:
            logits_clean_eff = logits_clean
            logits_adv_eff = logits_adv

        if is_benign.any():
            u_benign = self.compute_evasion_margin(logits_clean_eff[is_benign])
            loss[is_benign] = F.softplus(-u_benign)

        if is_mal.any():
            y_m = targets[is_mal]
            u_adv = self.compute_evasion_margin(logits_adv_eff[is_mal])
            bin_adv_loss = self.omega[y_m] * F.softplus(u_adv)

            if self.global_la:
                la_clean = self.mal_subspace_ce_loss(logits_clean_eff[is_mal], y_m)
                la_adv = self.mal_subspace_ce_loss(logits_adv_eff[is_mal], y_m)
            else:
                la_clean = self.mal_subspace_la_loss(logits_clean_eff[is_mal], y_m)
                la_adv = self.mal_subspace_la_loss(logits_adv_eff[is_mal], y_m)

            loss[is_mal] = bin_adv_loss + self.lambda_fine * 0.5 * (la_clean + la_adv)

        return loss.mean()


class HDCATEMA:
    """FP32 Exponential Moving Average parameter shadow with warmup for HD-CAT."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.step = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone().to(dtype=torch.float32)
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d_eff = min(self.decay, (1.0 + float(self.step)) / (10.0 + float(self.step)))
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d_eff).add_(p.detach().to(dtype=torch.float32), alpha=1.0 - d_eff)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))


def hd_cat_step(
    model: nn.Module,
    x_phys: torch.Tensor,
    y: torch.Tensor,
    loss_fn: HDCATLoss,
    repair_op: Any,
    step_size: float | torch.Tensor,
    *,
    steps: int = 5,
    alpha_in: float = 0.1,
    budget_cfg: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Perform one HD-CAT inner worst-case search + outer decoupled loss step in FP32.
    Inner search targets u(x') + alpha_in * L_fine^M(x', y) inside C_FD_DAG(x)
    with 50% feasible random initialization, multi-scale step jitter, and worst-case tracking.
    """
    if x_phys.dtype != torch.float32:
        raise TypeError(f"hd_cat_step expects float32 x_phys, got {x_phys.dtype}")

    logits_clean = model(x_phys)
    adv_mask = y != loss_fn.benign_idx
    if not adv_mask.any() or int(steps) <= 0:
        loss = loss_fn(logits_clean, logits_clean, y)
        return loss, {"loss_total": float(loss.detach().item())}

    x_sub = x_phys[adv_mask].detach()
    y_sub = y[adv_mask]
    n_sub = int(x_sub.shape[0])
    step_t = torch.as_tensor(step_size, dtype=torch.float32, device=x_phys.device)

    was_training = model.training
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            lo_d, hi_d, min_step = repair_op.feasible_delta_bounds(x_sub, budget_cfg)
            span = (hi_d - lo_d).clamp(min=0.0)

            # 50% feasible random initialization inside C(x)
            rand_init_mask = torch.rand((n_sub, 1), device=x_sub.device, dtype=torch.float32) < 0.5
            u_scale = 0.05 + 0.95 * torch.rand((n_sub, 1), device=x_sub.device, dtype=torch.float32)
            delta_rand = lo_d + torch.rand_like(x_sub) * span * u_scale
            delta_init = torch.where(rand_init_mask, delta_rand, torch.zeros_like(x_sub))

            # Multi-scale dynamic step jitter: mix small (0.02-0.15) & full (0.25-1.0) feasible scales
            is_small = torch.rand((n_sub, 1), device=x_sub.device, dtype=torch.float32) < 0.4
            small_mult = 0.02 + 0.13 * torch.rand((n_sub, 1), device=x_sub.device, dtype=torch.float32)
            full_mult = 0.25 + 0.75 * torch.rand((n_sub, 1), device=x_sub.device, dtype=torch.float32)
            jitter = 0.5 + torch.rand((n_sub, 1), device=x_sub.device, dtype=torch.float32)  # U(0.5, 1.5)
            base_step = torch.where(
                span > 0.0,
                torch.maximum(span * torch.where(is_small, small_mult, full_mult), torch.minimum(min_step, span)),
                torch.zeros_like(span),
            )
            step_eff = torch.maximum(base_step * jitter, torch.minimum(step_t, span))

            # Initialize worst-case tracking from clean repaired point (delta=0)
            best_x_adv = repair_op.repair(x_sub, torch.zeros_like(x_sub), budget_cfg)
            best_logits = model(best_x_adv)
            best_obj = loss_fn.compute_evasion_margin(best_logits)
            if alpha_in > 0.0:
                best_obj = best_obj + float(alpha_in) * loss_fn.mal_subspace_ce_loss(best_logits, y_sub)

            x_init = repair_op.repair(x_sub, delta_init, budget_cfg)
            x_next = x_init
            delta = (x_init - x_sub).detach()

        for _ in range(int(steps)):
            delta.requires_grad_(True)
            x_cand = repair_op.repair(x_sub, delta, budget_cfg)
            logits_cand = model(x_cand)
            obj = loss_fn.compute_evasion_margin(logits_cand)
            if alpha_in > 0.0:
                obj = obj + float(alpha_in) * loss_fn.mal_subspace_ce_loss(logits_cand, y_sub)

            with torch.no_grad():
                better = obj > best_obj
                if better.any():
                    best_obj = torch.where(better, obj, best_obj)
                    best_x_adv = torch.where(better.unsqueeze(-1), x_cand.detach(), best_x_adv)

            grad = torch.autograd.grad(obj.sum(), delta, only_inputs=True)[0]
            with torch.no_grad():
                delta_next = delta.detach() + step_eff * grad.sign()
                x_next = repair_op.repair(x_sub, delta_next, budget_cfg)
                delta = (x_next - x_sub).detach()

        with torch.no_grad():
            x_final = x_next
            logits_final = model(x_final)
            obj_final = loss_fn.compute_evasion_margin(logits_final)
            if alpha_in > 0.0:
                obj_final = obj_final + float(alpha_in) * loss_fn.mal_subspace_ce_loss(logits_final, y_sub)
            better_final = obj_final > best_obj
            if better_final.any():
                best_x_adv = torch.where(better_final.unsqueeze(-1), x_final, best_x_adv)
            best_x_adv = best_x_adv.detach()
    finally:
        for p, req in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(req)
        model.train(was_training)

    logits_adv = logits_clean.clone()
    logits_adv[adv_mask] = model(best_x_adv)
    loss = loss_fn(logits_clean, logits_adv, y)
    return loss, {"loss_total": float(loss.detach().item())}
