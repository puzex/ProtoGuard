"""Direction-aware physical-space Constrained PGD (C-PGD) attack."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.ac_trades import compute_malicious_score_from_logits, compute_u_margin


class DirectionAwareCPGD:
    """Physical-space constrained PGD optimizing benign evasion within C(x)."""

    def __init__(
        self,
        model: nn.Module,
        repair_op: Any,
        benign_idx: int,
        budget_cfg: dict[str, Any] | None = None,
        steps: int = 40,
        step_size: float | torch.Tensor = 1.0,
        n_restarts: int = 1,
        objective: str = "margin",
        k1: float = 1.0,
        random_init: bool = True,
        use_feasible_scale: bool = True,
        projected_grad: bool = False,
        step_scale: float = 1.0,
        seed: int | None = None,
    ) -> None:
        if objective not in ("margin", "log_q", "surrogate"):
            raise ValueError(f"Unsupported C-PGD objective: {objective!r}")
        if steps < 0 or n_restarts < 1:
            raise ValueError("steps must be >= 0 and n_restarts >= 1")

        self.model = model
        self.repair_op = repair_op
        self.benign_idx = int(benign_idx)
        self.budget_cfg = budget_cfg
        self.steps = int(steps)
        self.step_size = step_size
        self.n_restarts = int(n_restarts)
        self.objective = objective
        self.k1 = float(k1)
        self.random_init = bool(random_init)
        self.use_feasible_scale = bool(use_feasible_scale)
        self.projected_grad = bool(projected_grad)
        self.step_scale = float(step_scale)
        self.seed = seed

    def _compute_objective(
        self,
        logits: torch.Tensor,
        log_p_clean: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = compute_u_margin(logits, self.benign_idx)
        if self.objective == "margin":
            obj = u
        elif self.objective == "log_q":
            obj = -F.softplus(-u)
        else:
            assert log_p_clean is not None
            log_p = F.log_softmax(logits, dim=-1)
            kl = F.kl_div(log_p, log_p_clean, reduction="none", log_target=True).sum(dim=-1)
            log_q = -F.softplus(-u)
            obj = kl + self.k1 * log_q
        return obj, u

    def attack(
        self,
        x_phys: torch.Tensor,
        y: torch.Tensor | None = None,
        tau: float | None = None,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, list[float]]]:
        """Run direction-aware C-PGD on physical float32 inputs."""
        if x_phys.dtype != torch.float32:
            raise TypeError(f"DirectionAwareCPGD expects float32 input, got {x_phys.dtype}")

        device = x_phys.device
        x_orig = x_phys.detach()
        step_t = torch.as_tensor(self.step_size, dtype=torch.float32, device=device)
        use_bounds = self.use_feasible_scale and hasattr(self.repair_op, "feasible_delta_bounds")
        if use_bounds:
            lo_d, hi_d, min_step = self.repair_op.feasible_delta_bounds(x_orig, self.budget_cfg)
            span = (hi_d - lo_d).clamp(min=0.0)
            step_raw = span * (2.5 / float(max(1, self.steps))) * self.step_scale
            step_eff = torch.where(
                span > 0.0,
                torch.maximum(step_raw, torch.minimum(min_step, span)),
                torch.zeros_like(span),
            )
        else:
            lo_d = None
            span = None
            step_eff = step_t

        was_training = self.model.training
        saved_req_grad = [p.requires_grad for p in self.model.parameters()]

        rng_gen: torch.Generator | None = None
        if self.seed is not None:
            rng_gen = torch.Generator(device=device)
            rng_gen.manual_seed(int(self.seed))

        best_x = self.repair_op.repair(x_orig, torch.zeros_like(x_orig), self.budget_cfg).detach()
        best_u = torch.full((x_orig.shape[0],), -float("inf"), dtype=torch.float32, device=device)

        step_obj_accum = [0.0 for _ in range(self.steps)]
        step_evaded_best = torch.zeros(x_orig.shape[0], dtype=torch.bool, device=device)
        evasion_trace: list[float] = []

        try:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)

            with torch.no_grad():
                logits_clean = self.model(x_orig)
                log_p_clean = F.log_softmax(logits_clean, dim=-1)
                _, u_zero = self._compute_objective(self.model(best_x), log_p_clean)
                best_u = u_zero.clone()
                if tau is not None:
                    s_zero = torch.sigmoid(-best_u)
                    step_evaded_best = s_zero < float(tau)

            for restart_idx in range(self.n_restarts):
                if self.random_init and self.steps > 0:
                    if rng_gen is not None:
                        rand_u = torch.rand(x_orig.shape, generator=rng_gen, device=device, dtype=torch.float32)
                    else:
                        rand_u = torch.rand_like(x_orig)
                    if use_bounds and lo_d is not None and span is not None:
                        init_factor = min(1.0, self.step_scale)
                        init_lo = lo_d * init_factor
                        init_hi = hi_d * init_factor
                        delta_init = init_lo + rand_u * (init_hi - init_lo)
                    else:
                        delta_init = rand_u * step_t
                else:
                    delta_init = torch.zeros_like(x_orig)

                x_init = self.repair_op.repair(x_orig, delta_init, self.budget_cfg)
                delta = (x_init - x_orig).detach()

                for step_idx in range(self.steps):
                    if self.projected_grad:
                        x_cand = self.repair_op.repair(x_orig, delta, self.budget_cfg).detach().requires_grad_(True)
                    else:
                        delta.requires_grad_(True)
                        x_cand = self.repair_op.repair(x_orig, delta, self.budget_cfg)

                    logits_cand = self.model(x_cand)
                    obj, u_cand = self._compute_objective(logits_cand, log_p_clean)

                    with torch.no_grad():
                        step_obj_accum[step_idx] += float(obj.mean().item())
                        improved = u_cand > best_u
                        if improved.any():
                            best_u = torch.where(improved, u_cand, best_u)
                            best_x = torch.where(improved.unsqueeze(-1), x_cand.detach(), best_x)
                        if return_trace and tau is not None and restart_idx == 0:
                            s_cand = compute_malicious_score_from_logits(logits_cand, self.benign_idx)
                            step_evaded_best = step_evaded_best | (s_cand < float(tau))
                            evasion_trace.append(float(step_evaded_best.float().mean().item()))

                    if self.projected_grad:
                        grad = torch.autograd.grad(obj.sum(), x_cand, only_inputs=True)[0]
                        with torch.no_grad():
                            delta_next = (x_cand.detach() - x_orig) + step_eff * grad.sign()
                            x_next = self.repair_op.repair(x_orig, delta_next, self.budget_cfg)
                            delta = (x_next - x_orig).detach()
                    else:
                        grad = torch.autograd.grad(obj.sum(), delta, only_inputs=True)[0]
                        with torch.no_grad():
                            delta_next = delta.detach() + step_eff * grad.sign()
                            x_next = self.repair_op.repair(x_orig, delta_next, self.budget_cfg)
                            delta = (x_next - x_orig).detach()

                with torch.no_grad():
                    x_final = self.repair_op.repair(x_orig, delta, self.budget_cfg).detach()
                    u_final = compute_u_margin(self.model(x_final), self.benign_idx)
                    improved = u_final > best_u
                    if improved.any():
                        best_u = torch.where(improved, u_final, best_u)
                        best_x = torch.where(improved.unsqueeze(-1), x_final, best_x)
        finally:
            for p, req in zip(self.model.parameters(), saved_req_grad):
                p.requires_grad_(req)
            self.model.train(was_training)

        if return_trace:
            trace = {
                "mean_objective": [val / float(self.n_restarts) for val in step_obj_accum],
                "evasion_rate": evasion_trace,
            }
            return best_x.detach(), trace
        return best_x.detach()
