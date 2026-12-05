"""Unified physical-space adapter for TabularBench (CAA & score-based black-box Moeva2)."""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

# pymoo==0.5.0 references deprecated NumPy <1.24 aliases while we pin numpy==1.26.4.
# Inspect np.__dict__ directly (not hasattr) to avoid triggering NumPy __getattr__ warnings.
for _alias, _builtin in (
    ("object", object),
    ("float", float),
    ("int", int),
    ("bool", bool),
):
    if _alias not in np.__dict__:
        setattr(np, _alias, _builtin)

from tabularbench.attacks.caa.caa import ConstrainedAutoAttack, ConstrainedMultiAttack
from tabularbench.attacks.capgd.capgd import CAPGD
from tabularbench.attacks.moeva.moeva import Moeva2
from tabularbench.constraints.constraints import Constraints
from tabularbench.constraints.relation_constraint import (
    EqualConstraint,
    Feature,
    LessEqualConstraint,
)
from tabularbench.models.tab_scaler import TabScaler

from src.constraints.fd_dag import FDDAGSpec
from src.constraints.repair import ConstraintRepairOperator
from src.losses.ac_trades import compute_u_margin


class CalibratedBinaryModule(nn.Module):
    """Wrap multi-class NIDSClassifier into calibrated 2-logit module [benign, malicious]."""

    def __init__(
        self,
        model: nn.Module,
        benign_idx: int,
        tau: float,
    ) -> None:
        super().__init__()
        self.model = model
        self.benign_idx = int(benign_idx)
        tau_clamped = min(max(float(tau), 1e-7), 1.0 - 1e-7)
        self.register_buffer(
            "log_tau_odds",
            torch.tensor(math.log(tau_clamped / (1.0 - tau_clamped)), dtype=torch.float32),
        )

    def forward(self, x_phys: torch.Tensor) -> torch.Tensor:
        x_in = x_phys.to(dtype=torch.float32)
        logits = self.model(x_in)
        u = compute_u_margin(logits, self.benign_idx)
        # P(class 1 = Malicious) = sigmoid(-(u + log(tau/(1-tau)))) >= 0.5 iff S_mal >= tau
        benign_logit = u + self.log_tau_odds.to(device=u.device, dtype=torch.float32)
        mal_logit = torch.zeros_like(benign_logit)
        return torch.stack([benign_logit, mal_logit], dim=-1)


class ProtoGuardTBModel:
    """TabularBench-compatible wrapper exposing wrapper_model & predict_proba."""

    def __init__(
        self,
        model: nn.Module,
        benign_idx: int,
        tau: float,
        device: torch.device | None = None,
        eval_batch_size: int = 4096,
    ) -> None:
        if device is None:
            device = next(model.parameters()).device
        self.device = device
        self.eval_batch_size = int(eval_batch_size)
        self.wrapper_model = CalibratedBinaryModule(model, benign_idx, tau).to(self.device).eval()

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
        else:
            x_np = np.asarray(x)
        x_np = np.ascontiguousarray(x_np, dtype=np.float32)
        n = x_np.shape[0]
        if n == 0:
            return np.empty((0, 2), dtype=np.float32)

        probs_out: list[np.ndarray] = []
        for start in range(0, n, self.eval_batch_size):
            batch = torch.from_numpy(x_np[start : start + self.eval_batch_size]).to(self.device)
            logits = self.wrapper_model(batch)
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
            probs_out.append(probs)
        return np.concatenate(probs_out, axis=0)


class CalibratedEstimatorTBModel:
    """TabularBench-compatible wrapper for non-PyTorch estimators exposing .predict_proba(x)."""

    def __init__(self, estimator: Any, benign_idx: int, tau: float) -> None:
        self.estimator = estimator
        self.benign_idx = int(benign_idx)
        self.tau = min(max(float(tau), 1e-7), 1.0 - 1e-7)

    def predict_proba(self, x: np.ndarray | torch.Tensor) -> np.ndarray:
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        x_np = np.ascontiguousarray(x_np, dtype=np.float32)
        if x_np.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        raw_probs = np.asarray(self.estimator.predict_proba(x_np), dtype=np.float64)
        s_mal = np.clip(1.0 - raw_probs[:, self.benign_idx], 1e-7, 1.0 - 1e-7)
        num = s_mal * (1.0 - self.tau)
        den = num + (1.0 - s_mal) * self.tau
        p_mal = num / np.maximum(den, 1e-12)
        p_ben = 1.0 - p_mal
        return np.stack([p_ben, p_mal], axis=-1).astype(np.float32)


def _make_tb_model(model: Any, benign_idx: int, tau: float) -> Any:
    if isinstance(model, nn.Module):
        cpu_model = copy.deepcopy(model).to(torch.device("cpu")).eval()
        return ProtoGuardTBModel(
            model=cpu_model, benign_idx=benign_idx, tau=tau, device=torch.device("cpu")
        )
    if hasattr(model, "predict_proba"):
        return CalibratedEstimatorTBModel(model, benign_idx=benign_idx, tau=tau)
    raise TypeError(f"Unsupported model type for TabularBench adapter: {type(model)!r}")


def build_tb_constraints_and_scaler(
    spec: FDDAGSpec,
    x_ref: np.ndarray,
    budget_cfg: dict[str, Any] | None = None,
) -> tuple[Constraints, TabScaler]:
    """Construct physical-space TabularBench Constraints and fitted TabScaler for CIC or UNSW."""
    budget = dict(spec.default_budget)
    if budget_cfg is not None:
        budget.update({k: float(v) for k, v in budget_cfg.items()})

    x_arr = np.asarray(x_ref, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[1] != len(spec.feature_names):
        raise ValueError(f"Expected x_ref shape (N, {len(spec.feature_names)}), got {x_arr.shape}")

    int_set = set(spec.integer_features)
    imm_or_env = set(spec.immutable) | set(spec.env)
    mono_set = set(spec.monotonic_nonneg_primitives)
    schema = str(spec.extractor.get("dataset_schema", ""))

    feature_types = np.array(
        ["int" if name in int_set else "real" for name in spec.feature_names],
        dtype=object,
    )
    mutable_features = np.array(
        [name not in imm_or_env for name in spec.feature_names],
        dtype=bool,
    )

    col_min = np.nanmin(x_arr, axis=0)
    col_max = np.nanmax(x_arr, axis=0)

    max_extra_pkts = float(budget.get("max_extra_fwd_pkts", 10.0))
    max_extra_bytes = float(budget.get("max_extra_fwd_bytes", 4096.0))
    max_extra_delay = float(budget.get("max_extra_delay_us", 10_000_000.0))
    max_extra_delay_sec = float(budget.get("max_extra_delay_sec", 10.0))
    max_extra_hdr = float(budget.get("max_extra_hdr_bytes_per_pkt", 40.0))

    lower_bounds: list[Any] = []
    upper_bounds: list[Any] = []
    for j, name in enumerate(spec.feature_names):
        if name in mono_set:
            lower_bounds.append("dynamic")
        elif name in imm_or_env:
            lower_bounds.append(float(col_min[j]))
        else:
            lower_bounds.append(0.0 if col_min[j] >= 0.0 else float(col_min[j]))

        hi = float(col_max[j])
        if schema == "unsw_nb15_42_features":
            if name == "spkts":
                hi += max_extra_pkts
            elif name == "sbytes":
                hi += max_extra_bytes
            elif name == "dur":
                hi += max_extra_delay_sec
            elif name in ("sinpkt", "sjit"):
                hi += max_extra_delay_sec * 1000.0
            elif name == "sloss":
                hi += max_extra_pkts
            elif name == "smean":
                hi = max(hi, 1500.0)
            elif name in ("rate", "sload", "dload"):
                hi = max(hi * 2.0, hi + 1e6)
            else:
                hi += max(1.0, abs(hi) * 0.25)
        elif schema == "ciciot2023_32_features":
            if name == "mean_packet_size":
                hi = max(hi + float(budget.get("max_extra_mean_bytes", 512.0)), 1514.0)
            elif name in ("min_packet_size", "max_packet_size"):
                hi = max(hi, 1514.0)
            elif name == "std_packet_size":
                hi = max(hi, 800.0)
            elif name == "packet_size_variance":
                hi = max(hi, 640000.0)
            elif name == "inter_arrival_time":
                hi += float(budget.get("max_extra_iat_sec", 1.0))
            elif name == "header_length":
                hi = max(hi, 60.0)
            elif name == "rate":
                hi = max(hi * 2.0, hi + 1e6)
            elif "flag_number" in name:
                hi = 1.0
            else:
                hi += max(1.0, abs(hi) * 0.25)
        else:
            if name == "Total Fwd Packet":
                hi += max_extra_pkts
            elif name in ("Total Length of Fwd Packet", "Fwd Bytes/Bulk Avg", "Subflow Fwd Bytes"):
                hi += max_extra_bytes
            elif name in ("Fwd Header Length", "Fwd Seg Size Min"):
                hi += max(
                    max_extra_hdr * (float(col_max[spec.index("Total Fwd Packet")]) + max_extra_pkts),
                    60.0,
                )
            elif "Duration" in name or "IAT" in name or "Active" in name or "Idle" in name or "Flow Time" in name:
                hi += max_extra_delay
            elif name in ("Fwd Packet Length Max", "Packet Length Max"):
                hi = max(hi, 1480.0)
            elif name in ("Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Fwd Bulk Rate Avg"):
                hi = max(hi * 2.0, hi + 1e6)
            else:
                hi += max(1.0, abs(hi) * 0.25)

        if name not in imm_or_env:
            lo_num = float(col_min[j]) if lower_bounds[-1] == "dynamic" else float(lower_bounds[-1])
            if hi <= lo_num:
                hi = lo_num + 1.0
        upper_bounds.append(float(hi))

    lb_arr = np.array(lower_bounds, dtype=object)
    ub_arr = np.array(upper_bounds, dtype=object)

    if schema == "unsw_nb15_42_features":
        relation_constraints = [
            LessEqualConstraint(Feature("sloss"), Feature("spkts")),
            LessEqualConstraint(Feature("spkts"), Feature("sbytes")),
        ]
    elif schema == "ciciot2023_32_features":
        relation_constraints = [
            LessEqualConstraint(Feature("min_packet_size"), Feature("mean_packet_size")),
            LessEqualConstraint(Feature("mean_packet_size"), Feature("max_packet_size")),
            LessEqualConstraint(Feature("ack_flag_number"), Feature("tcp")),
            LessEqualConstraint(Feature("psh_flag_number"), Feature("tcp")),
        ]
    else:
        relation_constraints = [
            LessEqualConstraint(Feature("Fwd IAT Total"), Feature("Flow Duration")),
            LessEqualConstraint(Feature("Fwd Packet Length Min"), Feature("Fwd Packet Length Mean")),
            LessEqualConstraint(Feature("Fwd Packet Length Mean"), Feature("Fwd Packet Length Max")),
            EqualConstraint(Feature("Average Packet Size"), Feature("Packet Length Mean")),
            EqualConstraint(Feature("Fwd Segment Size Avg"), Feature("Fwd Packet Length Mean")),
        ]

    constraints = Constraints(
        feature_types=feature_types,
        mutable_features=mutable_features,
        lower_bounds=lb_arr,
        upper_bounds=ub_arr,
        relation_constraints=relation_constraints,
        feature_names=list(spec.feature_names),
    )

    scaler = TabScaler(num_scaler="min_max", one_hot_encode=False)
    x_fit = torch.from_numpy(np.ascontiguousarray(x_arr, dtype=np.float32))
    scaler.fit(x_fit, x_type=feature_types)
    return constraints, scaler


class RepairedObjectiveWrapper:
    """Wrap a calibrated TB model so every candidate evaluated by CAPGD/Moeva2 is FD-DAG repaired."""

    def __init__(
        self,
        tb_model: Any,
        repair_op: ConstraintRepairOperator,
        x_orig_phys: np.ndarray,
        budget_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.tb_model = tb_model
        self.wrapper_model = getattr(tb_model, "wrapper_model", None)
        self.repair_op = repair_op
        self.x_orig_t = torch.from_numpy(np.ascontiguousarray(x_orig_phys, dtype=np.float32))
        self.budget_cfg = budget_cfg

    def predict_proba(self, x: np.ndarray | torch.Tensor) -> np.ndarray:
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        x_np = np.ascontiguousarray(x_np, dtype=np.float32)
        if x_np.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        n_orig = int(self.x_orig_t.shape[0])
        if x_np.shape[0] == n_orig:
            x_anchor = self.x_orig_t
        elif n_orig > 0 and x_np.shape[0] % n_orig == 0:
            rep = x_np.shape[0] // n_orig
            x_anchor = np.repeat(self.x_orig_t.numpy()[:, np.newaxis, :], rep, axis=1).reshape(-1, x_np.shape[1])
            x_anchor = torch.from_numpy(x_anchor)
        else:
            return self.tb_model.predict_proba(x_np)

        x_cand_t = torch.from_numpy(x_np)
        with torch.no_grad():
            x_rep = self.repair_op.repair(x_anchor, x_cand_t - x_anchor, self.budget_cfg)
        return self.tb_model.predict_proba(x_rep.numpy())


class FDRepairedCAPGD(CAPGD):
    """CAPGD subclass applying in-loop straight-through FD-DAG repair before forwarding."""

    def __init__(
        self,
        *args: Any,
        repair_op: ConstraintRepairOperator,
        budget_cfg: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.repair_op = repair_op
        self.budget_cfg = budget_cfg
        self._active_x_orig: torch.Tensor | None = None

    def get_logits(self, inputs: torch.Tensor, labels: Any = None, *args: Any, **kwargs: Any) -> torch.Tensor:
        x_phys = self.scaler.inverse_transform(inputs)
        if self._active_x_orig is not None and x_phys.shape[0] == self._active_x_orig.shape[0]:
            anchor = self._active_x_orig.to(device=x_phys.device, dtype=torch.float32)
            with torch.no_grad():
                x_rep = self.repair_op.repair(anchor, x_phys.detach() - anchor, self.budget_cfg)
            x_phys = x_phys + (x_rep - x_phys).detach()
        return self.model(x_phys)

    def attack_single_run(self, x_in: torch.Tensor, y_in: torch.Tensor, n_restart: int) -> Any:
        self._active_x_orig = self.scaler.inverse_transform(x_in).detach()
        return super().attack_single_run(x_in, y_in, n_restart)

    def perturb(self, x_in: torch.Tensor, y_in: torch.Tensor, x_in_unscaled: torch.Tensor, best_loss: bool = False, cheap: bool = True) -> Any:
        self._active_x_orig = x_in_unscaled.detach()
        return super().perturb(x_in, y_in, x_in_unscaled, best_loss=best_loss, cheap=cheap)


def run_caa_attack(
    model: nn.Module,
    x_mal_phys: np.ndarray | torch.Tensor,
    repair_op: ConstraintRepairOperator,
    spec: FDDAGSpec,
    benign_idx: int,
    tau: float,
    x_ref: np.ndarray,
    budget_cfg: dict[str, Any] | None = None,
    *,
    eps: float = 1.0,
    norm: str = "Linf",
    steps: int = 40,
    n_restarts: int = 4,
    n_gen: int = 15,
    n_offsprings: int = 25,
    n_jobs: int = 1,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Run TabularBench ConstrainedAutoAttack (CAA) with in-loop FD-DAG repair."""
    x_mal_np = (
        x_mal_phys.detach().cpu().numpy()
        if isinstance(x_mal_phys, torch.Tensor)
        else np.asarray(x_mal_phys)
    )
    x_mal_np = np.ascontiguousarray(x_mal_np, dtype=np.float32)
    n_samples = x_mal_np.shape[0]
    if n_samples == 0:
        return x_mal_np.copy(), 0.0

    x_bounds = np.vstack([np.asarray(x_ref, dtype=np.float32), x_mal_np])
    constraints, scaler = build_tb_constraints_and_scaler(spec, x_bounds, budget_cfg=budget_cfg)
    tb_model = _make_tb_model(model, benign_idx=benign_idx, tau=tau)
    rep_obj = RepairedObjectiveWrapper(tb_model, repair_op=repair_op, x_orig_phys=x_mal_np, budget_cfg=budget_cfg)

    safe_jobs = min(max(1, int(n_jobs)), 8)
    prev_threads = torch.get_num_threads()
    t0 = time.perf_counter()
    try:
        if safe_jobs > 1:
            torch.set_num_threads(1)

        capgd_ce = FDRepairedCAPGD(
            constraints,
            scaler,
            tb_model.wrapper_model,
            rep_obj.predict_proba,
            repair_op=repair_op,
            budget_cfg=budget_cfg,
            eps=float(eps),
            norm=norm,
            seed=int(seed),
            verbose=False,
            loss="ce",
            n_restarts=int(n_restarts),
            fix_equality_constraints_end=False,
            fix_equality_constraints_iter=False,
            eps_margin=0.01,
            best_restart=False,
            steps=int(steps),
        )
        moeva = Moeva2(
            rep_obj,
            constraints=constraints,
            eps=float(eps),
            norm=norm,
            seed=int(seed),
            verbose=False,
            fun_distance_preprocess=scaler.transform,
            n_jobs=safe_jobs,
            n_gen=int(n_gen),
            n_offsprings=int(n_offsprings),
        )
        y_bin = np.ones(n_samples, dtype=np.int64)
        x_orig_t = torch.from_numpy(x_mal_np)

        # Evaluate CAPGD directly, repair all samples, and pass remaining non-evaded subset to Moeva2
        x_capgd_raw = capgd_ce(torch.from_numpy(x_mal_np), torch.from_numpy(y_bin))
        if isinstance(x_capgd_raw, torch.Tensor):
            x_capgd_raw = x_capgd_raw.detach().cpu().numpy()
        x_capgd_t = torch.from_numpy(np.ascontiguousarray(x_capgd_raw, dtype=np.float32))
        with torch.no_grad():
            x_best_t = repair_op.repair(x_orig_t, x_capgd_t - x_orig_t, budget_cfg)

        p_best = tb_model.predict_proba(x_best_t.numpy())[:, 1]
        fails = np.where(p_best >= 0.5)[0]
        if fails.size > 0:
            x_fail_np = np.ascontiguousarray(x_mal_np[fails], dtype=np.float32)
            fail_rep_obj = RepairedObjectiveWrapper(
                tb_model, repair_op=repair_op, x_orig_phys=x_fail_np, budget_cfg=budget_cfg
            )
            moeva.model = fail_rep_obj
            cands = moeva(x_fail_np, np.ones(len(fails), dtype=np.int64))
            if cands.ndim == 2:
                cands = cands[:, np.newaxis, :]
            n_pop_out = cands.shape[1]
            x_fail_rep = np.repeat(x_fail_np[:, np.newaxis, :], n_pop_out, axis=1).reshape(-1, x_mal_np.shape[1])
            cands_flat = np.ascontiguousarray(cands.reshape(-1, x_mal_np.shape[1]), dtype=np.float32)
            with torch.no_grad():
                repaired_flat = repair_op.repair(
                    torch.from_numpy(x_fail_rep),
                    torch.from_numpy(cands_flat) - torch.from_numpy(x_fail_rep),
                    budget_cfg,
                ).numpy()
            probs_mal = tb_model.predict_proba(repaired_flat)[:, 1].reshape(len(fails), n_pop_out)
            best_pop_idx = np.argmin(probs_mal, axis=1)
            best_fail_probs = probs_mal[np.arange(len(fails)), best_pop_idx]
            repaired_3d = repaired_flat.reshape(len(fails), n_pop_out, x_mal_np.shape[1])
            chosen_fail = repaired_3d[np.arange(len(fails)), best_pop_idx, :]
            improved = best_fail_probs < p_best[fails]
            if improved.any():
                x_best_t[torch.from_numpy(fails[improved])] = torch.from_numpy(
                    chosen_fail[improved].astype(np.float32)
                )

        elapsed = time.perf_counter() - t0
    finally:
        torch.set_num_threads(prev_threads)

    return x_best_t.numpy().astype(np.float32), float(elapsed)


def run_moeva2_attack(
    model: Any,
    x_mal_phys: np.ndarray | torch.Tensor,
    repair_op: Any,
    spec: FDDAGSpec,
    benign_idx: int,
    tau: float,
    x_ref: np.ndarray,
    budget_cfg: dict[str, Any] | None = None,
    *,
    norm: str = "Linf",
    n_gen: int = 10,
    n_pop: int = 20,
    n_offsprings: int = 20,
    n_jobs: int = 1,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Run score-based black-box Moeva2 in physical space + FD-DAG repair."""
    x_mal_np = (
        x_mal_phys.detach().cpu().numpy()
        if isinstance(x_mal_phys, torch.Tensor)
        else np.asarray(x_mal_phys)
    )
    x_mal_np = np.ascontiguousarray(x_mal_np, dtype=np.float32)
    n_samples = x_mal_np.shape[0]
    if n_samples == 0:
        return x_mal_np.copy(), 0.0

    x_bounds = np.vstack([np.asarray(x_ref, dtype=np.float32), x_mal_np])
    constraints, scaler = build_tb_constraints_and_scaler(spec, x_bounds, budget_cfg=budget_cfg)
    tb_model = _make_tb_model(model, benign_idx=benign_idx, tau=tau)
    rep_obj = RepairedObjectiveWrapper(tb_model, repair_op=repair_op, x_orig_phys=x_mal_np, budget_cfg=budget_cfg)

    safe_jobs = min(max(1, int(n_jobs)), 8)
    prev_threads = torch.get_num_threads()
    t0 = time.perf_counter()
    try:
        if safe_jobs > 1:
            torch.set_num_threads(1)
        moeva = Moeva2(
            model=rep_obj,
            constraints=constraints,
            norm=norm,
            fun_distance_preprocess=scaler.transform,
            n_gen=int(n_gen),
            n_pop=int(n_pop),
            n_offsprings=int(n_offsprings),
            seed=int(seed),
            n_jobs=safe_jobs,
            verbose=0,
        )
        y_bin = np.ones(n_samples, dtype=np.int64)
        # Moeva2 returns shape (N, n_pop, D)
        cands = moeva(x_mal_np, y_bin)
        if cands.ndim == 2:
            cands = cands[:, np.newaxis, :]

        n_pop_out = cands.shape[1]
        x_orig_rep = np.repeat(x_mal_np[:, np.newaxis, :], n_pop_out, axis=1).reshape(-1, x_mal_np.shape[1])
        cands_flat = np.ascontiguousarray(cands.reshape(-1, x_mal_np.shape[1]), dtype=np.float32)

        x_orig_t = torch.from_numpy(x_orig_rep)
        cands_t = torch.from_numpy(cands_flat)
        with torch.no_grad():
            repaired_flat = repair_op.repair(x_orig_t, cands_t - x_orig_t, budget_cfg).numpy()

        probs_mal = tb_model.predict_proba(repaired_flat)[:, 1].reshape(n_samples, n_pop_out)
        best_pop_idx = np.argmin(probs_mal, axis=1)
        repaired_3d = repaired_flat.reshape(n_samples, n_pop_out, x_mal_np.shape[1])
        best_adv = repaired_3d[np.arange(n_samples), best_pop_idx, :].astype(np.float32)
        elapsed = time.perf_counter() - t0
    finally:
        torch.set_num_threads(prev_threads)

    return np.ascontiguousarray(best_adv, dtype=np.float32), float(elapsed)
