"""CFA baseline: Class-wise Calibrated Fair Adversarial Training (Wei et al., CVPR 2023)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CFAClassState:
    """Track per-class logit margin adjustments and EMA robust accuracy for class-wise radii."""

    def __init__(
        self,
        num_classes: int,
        class_counts: np.ndarray,
        base_eps: float = 0.25,
        tau_margin: float = 0.5,
        ema_momentum: float = 0.9,
    ) -> None:
        self.num_classes = int(num_classes)
        self.base_eps = float(base_eps)
        self.ema_momentum = float(ema_momentum)

        counts = np.asarray(class_counts, dtype=np.float64).reshape(-1)
        if counts.shape[0] != self.num_classes:
            raise ValueError(f"Expected {self.num_classes} counts, got {counts.shape[0]}")

        total = float(np.maximum(counts.sum(), 1.0))
        priors = np.maximum(counts / total, 1e-12)
        adj = float(tau_margin) * np.log(priors)
        adj[counts <= 0] = 0.0
        self.logit_adj = torch.from_numpy(adj.astype(np.float32))
        self.class_rob_acc = torch.full((self.num_classes,), 0.5, dtype=torch.float32)

    def to(self, device: torch.device) -> "CFAClassState":
        self.logit_adj = self.logit_adj.to(device=device, dtype=torch.float32)
        self.class_rob_acc = self.class_rob_acc.to(device=device, dtype=torch.float32)
        return self

    def eps_per_class(self) -> torch.Tensor:
        eps = self.base_eps * (0.5 + self.class_rob_acc)
        return torch.clamp(eps, min=0.5 * self.base_eps, max=1.5 * self.base_eps)

    @torch.no_grad()
    def update(self, y: torch.Tensor, logits_adv: torch.Tensor) -> None:
        preds = torch.argmax(logits_adv, dim=-1)
        correct = (preds == y).to(dtype=torch.float32)
        m = self.ema_momentum
        for c in torch.unique(y).tolist():
            mask = y == int(c)
            batch_acc = correct[mask].mean()
            self.class_rob_acc[int(c)] = m * self.class_rob_acc[int(c)] + (1.0 - m) * batch_acc


class EMAWeightAverager:
    """Fairness-Aware Weight Averaging (FAWA) maintaining FP32 parameter shadows."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone().to(dtype=torch.float32)
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))


def cfa_loss(
    model: nn.Module,
    x_phys: torch.Tensor,
    y: torch.Tensor,
    scale: torch.Tensor,
    cfa_state: CFAClassState,
    *,
    steps: int = 5,
    beta: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute CFA class-calibrated L_inf TRADES loss in FP32."""
    if x_phys.dtype != torch.float32:
        raise TypeError(f"cfa_loss expects float32 x_phys, got {x_phys.dtype}")

    device = x_phys.device
    cfa_state.to(device)
    scale_dev = scale.to(device=device, dtype=torch.float32).reshape(1, -1)

    logits_clean = model(x_phys)
    loss_clean = F.cross_entropy(logits_clean + cfa_state.logit_adj.unsqueeze(0), y)

    eps_vec = cfa_state.eps_per_class()[y].unsqueeze(-1) * scale_dev
    step_vec = (2.5 / float(max(1, int(steps)))) * eps_vec

    was_training = model.training
    saved_req = [p.requires_grad for p in model.parameters()]
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            log_p_clean = F.log_softmax(model(x_phys), dim=-1)

        delta = (torch.rand_like(x_phys) * 2.0 - 1.0) * eps_vec
        for _ in range(int(steps)):
            delta.requires_grad_(True)
            log_p_adv = F.log_softmax(model(x_phys + delta), dim=-1)
            kl = F.kl_div(log_p_adv, log_p_clean, reduction="sum", log_target=True)
            grad = torch.autograd.grad(kl, delta, only_inputs=True)[0]
            with torch.no_grad():
                delta_cand = delta.detach() + step_vec * grad.sign()
                delta = torch.minimum(torch.maximum(delta_cand, -eps_vec), eps_vec)
        x_adv = (x_phys + delta.detach()).detach()
    finally:
        for p, req in zip(model.parameters(), saved_req):
            p.requires_grad_(req)
        model.train(was_training)

    logits_adv = model(x_adv)
    loss_rob = float(beta) * F.kl_div(
        F.log_softmax(logits_adv, dim=-1),
        F.log_softmax(logits_clean, dim=-1),
        reduction="batchmean",
        log_target=True,
    )
    loss_total = loss_clean + loss_rob
    cfa_state.update(y, logits_adv.detach())

    return loss_total, {
        "loss_total": float(loss_total.detach().item()),
        "loss_clean": float(loss_clean.detach().item()),
        "loss_rob": float(loss_rob.detach().item()),
    }
