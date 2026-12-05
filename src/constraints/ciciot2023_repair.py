"""CIC-IoT-2023 (32 window-invariant features) physical-unit Constraint Repair Operator & satisfaction checker."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.constraints.fd_dag import FDDAGSpec


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _safe_sqrt(val: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    cond = val > eps
    safe_v = torch.where(cond, val, torch.ones_like(val))
    return torch.where(cond, torch.sqrt(safe_v), torch.zeros_like(val))


class CICIoT2023ConstraintRepairOperator:
    """CIC-IoT-2023 physical-unit constraint repair operator compatible with ConstraintRepairOperator API."""

    def __init__(
        self,
        spec: FDDAGSpec,
        budget_cfg: dict[str, Any] | None = None,
        compile_cuda: bool = True,
    ) -> None:
        self.spec = spec
        self.default_budget = dict(spec.default_budget)
        if budget_cfg is not None:
            self.default_budget.update({k: float(v) for k, v in budget_cfg.items()})
        self.idx = spec.name_to_idx
        self._compile_cuda = bool(compile_cuda)
        self._compiled_fn_nograd: Any = None
        self._compiled_fn_grad: Any = None
        self._compiled_bounds_fn: Any = None

        self._mtu = float(spec.extractor.get("mtu_bytes", 1514.0))

        idx = self.idx
        self._i_hdr = int(idx["header_length"])
        self._i_rate = int(idx["rate"])
        self._i_tcp = int(idx["tcp"])
        self._i_min = int(idx["min_packet_size"])
        self._i_max = int(idx["max_packet_size"])
        self._i_mean = int(idx["mean_packet_size"])
        self._i_std = int(idx["std_packet_size"])
        self._i_iat = int(idx["inter_arrival_time"])
        self._i_var = int(idx["packet_size_variance"])
        self._flag_names = (
            "fin_flag_number",
            "syn_flag_number",
            "rst_flag_number",
            "psh_flag_number",
            "ack_flag_number",
            "ece_flag_number",
            "cwr_flag_number",
        )
        self._i_flags = tuple(int(idx[n]) for n in self._flag_names)

        updated_names = [
            "header_length",
            "rate",
            *self._flag_names,
            "min_packet_size",
            "max_packet_size",
            "mean_packet_size",
            "std_packet_size",
            "inter_arrival_time",
            "packet_size_variance",
        ]
        upd_slot = {name: slot for slot, name in enumerate(updated_names)}
        self._col_sources: tuple[tuple[bool, int], ...] = tuple(
            (True, upd_slot[name]) if name in upd_slot else (False, i)
            for i, name in enumerate(spec.feature_names)
        )

        bounds_cols = (
            self._i_mean,
            self._i_min,
            self._i_max,
            self._i_std,
            self._i_iat,
            self._i_hdr,
            *self._i_flags,
        )
        bounds_map = {col_idx: slot for slot, col_idx in enumerate(bounds_cols)}
        self._bounds_slot: tuple[int, ...] = tuple(
            bounds_map.get(i, -1) for i in range(len(spec.feature_names))
        )

    def _get_budget(self, budget_cfg: dict[str, Any] | None) -> dict[str, float]:
        if budget_cfg is None:
            return self.default_budget
        merged = dict(self.default_budget)
        merged.update({k: float(v) for k, v in budget_cfg.items()})
        return merged

    def _unpack_budget(self, budget_cfg: dict[str, Any] | None) -> tuple[float, float, float, float]:
        budget = self._get_budget(budget_cfg)
        return (
            float(budget.get("max_extra_mean_bytes", 512.0)),
            float(budget.get("max_extra_iat_sec", 1.0)),
            float(budget.get("max_extra_hdr_bytes", 40.0)),
            float(budget.get("max_flag_frac_delta", 0.25)),
        )

    def _repair_tensors(
        self,
        x_orig: torch.Tensor,
        delta: torch.Tensor,
        max_extra_mean_bytes: float,
        max_extra_iat_sec: float,
        max_extra_hdr_bytes: float,
        max_flag_frac_delta: float,
    ) -> torch.Tensor:
        tcp = torch.clamp(x_orig[:, self._i_tcp], min=0.0, max=1.0)
        is_tcp = tcp > 0.0

        orig_min = torch.clamp(torch.round(x_orig[:, self._i_min]), min=0.0)
        orig_max = torch.clamp(torch.round(x_orig[:, self._i_max]), min=orig_min)
        orig_mean = torch.clamp(x_orig[:, self._i_mean], min=orig_min, max=orig_max)
        orig_std = torch.clamp(x_orig[:, self._i_std], min=0.0)

        max_cap = torch.maximum(torch.full_like(orig_max, self._mtu), orig_max)
        mean_cap = torch.minimum(
            torch.full_like(orig_mean, max_extra_mean_bytes),
            torch.clamp(max_cap - orig_mean, min=0.0),
        )
        d_mean = torch.clamp(delta[:, self._i_mean], min=0.0)
        d_mean = torch.minimum(d_mean, mean_cap)
        mean_new = orig_mean + d_mean

        min_new = _ste_round(
            torch.clamp(
                orig_min + torch.clamp(delta[:, self._i_min], min=0.0),
                min=orig_min,
                max=mean_new,
            )
        )
        mean_new = torch.maximum(mean_new, min_new)

        max_lo = torch.maximum(orig_max, mean_new)
        max_new = _ste_round(
            torch.clamp(
                orig_max + torch.clamp(delta[:, self._i_max], min=0.0),
                min=max_lo,
                max=max_cap,
            )
        )
        mean_new = torch.clamp(mean_new, min=min_new, max=max_new)

        bd_var_max = (10.0 / 9.0) * torch.clamp((max_new - mean_new) * (mean_new - min_new), min=0.0)
        std_max = _safe_sqrt(bd_var_max)
        std_new = torch.clamp(torch.clamp(orig_std + delta[:, self._i_std], min=0.0), max=std_max)
        var_new = std_new * std_new

        iat0 = torch.clamp(x_orig[:, self._i_iat], min=0.0)
        rate0 = torch.clamp(x_orig[:, self._i_rate], min=0.0)
        d_iat = torch.clamp(delta[:, self._i_iat], min=0.0, max=max_extra_iat_sec)
        iat_new = iat0 + d_iat
        rate_scaled = torch.where(
            iat0 > 0.0,
            rate0 * (iat0 / torch.clamp(iat_new, min=1e-9)),
            torch.minimum(rate0, 1.0 / torch.clamp(iat_new, min=1e-9)),
        )
        rate_new = torch.where(d_iat > 0.0, rate_scaled, rate0)

        orig_hdr = torch.clamp(x_orig[:, self._i_hdr], min=0.0)
        hdr_max_cap = torch.maximum(orig_hdr, torch.full_like(orig_hdr, 60.0))
        hdr_cap = torch.where(
            is_tcp,
            torch.minimum(orig_hdr + max_extra_hdr_bytes * tcp, hdr_max_cap),
            orig_hdr,
        )
        hdr_new = torch.clamp(orig_hdr + torch.clamp(delta[:, self._i_hdr], min=0.0), min=orig_hdr, max=hdr_cap)

        flags_new = []
        for idx_f in self._i_flags:
            f0 = torch.minimum(torch.clamp(x_orig[:, idx_f], min=0.0), tcp)
            df = torch.clamp(delta[:, idx_f], min=-max_flag_frac_delta * tcp, max=max_flag_frac_delta * tcp)
            f_new = torch.minimum(torch.clamp(f0 + df, min=0.0), tcp)
            flags_new.append(torch.where(is_tcp, f_new, torch.zeros_like(f0)))

        updated_vals = [hdr_new, rate_new, *flags_new, min_new, max_new, mean_new, std_new, iat_new, var_new]
        cols = [
            updated_vals[src_idx] if is_upd else x_orig[:, src_idx]
            for is_upd, src_idx in self._col_sources
        ]
        return torch.stack(cols, dim=-1)

    def repair(
        self,
        x_orig: torch.Tensor,
        delta: torch.Tensor,
        budget_cfg: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if x_orig.dtype != torch.float32 or delta.dtype != torch.float32:
            raise TypeError(
                f"CICIoT2023ConstraintRepairOperator expects float32 tensors, got {x_orig.dtype} and {delta.dtype}"
            )
        b_mean, b_iat, b_hdr, b_flag = self._unpack_budget(budget_cfg)
        if x_orig.is_cuda and self._compile_cuda:
            if delta.requires_grad:
                if self._compiled_fn_grad is None:
                    try:
                        self._compiled_fn_grad = torch.compile(self._repair_tensors, dynamic=True)
                    except Exception:
                        self._compiled_fn_grad = None
                if self._compiled_fn_grad is not None:
                    try:
                        return self._compiled_fn_grad(x_orig, delta, b_mean, b_iat, b_hdr, b_flag)
                    except Exception:
                        self._compiled_fn_grad = None
            else:
                if self._compiled_fn_nograd is None:
                    try:
                        self._compiled_fn_nograd = torch.compile(self._repair_tensors, dynamic=True)
                    except Exception:
                        self._compiled_fn_nograd = None
                if self._compiled_fn_nograd is not None:
                    try:
                        return self._compiled_fn_nograd(x_orig, delta, b_mean, b_iat, b_hdr, b_flag)
                    except Exception:
                        self._compiled_fn_nograd = None

        return self._repair_tensors(x_orig, delta, b_mean, b_iat, b_hdr, b_flag)

    def _feasible_bounds_tensors(
        self,
        x_orig: torch.Tensor,
        max_extra_mean_bytes: float,
        max_extra_iat_sec: float,
        max_extra_hdr_bytes: float,
        max_flag_frac_delta: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(x_orig[:, 0])
        tcp = torch.clamp(x_orig[:, self._i_tcp], min=0.0, max=1.0)
        is_tcp = tcp > 0.0

        orig_min = torch.clamp(torch.round(x_orig[:, self._i_min]), min=0.0)
        orig_max = torch.clamp(torch.round(x_orig[:, self._i_max]), min=orig_min)
        orig_mean = torch.clamp(x_orig[:, self._i_mean], min=orig_min, max=orig_max)
        orig_std = torch.clamp(x_orig[:, self._i_std], min=0.0)
        max_cap = torch.maximum(torch.full_like(orig_max, self._mtu), orig_max)

        lo_mean = zeros
        hi_mean = torch.minimum(
            torch.full_like(orig_mean, max_extra_mean_bytes),
            torch.clamp(max_cap - orig_mean, min=0.0),
        )
        mean_hi = orig_mean + hi_mean

        lo_min = zeros
        hi_min = torch.clamp(mean_hi - orig_min, min=0.0)

        lo_max = zeros
        hi_max = torch.clamp(max_cap - orig_max, min=0.0)

        bd_var_hi = (10.0 / 9.0) * torch.clamp((max_cap - orig_min) * (max_cap - orig_min) * 0.25, min=0.0)
        std_hi = _safe_sqrt(bd_var_hi)
        lo_std = -orig_std
        hi_std = torch.clamp(std_hi - orig_std, min=0.0)

        lo_iat = zeros
        hi_iat = torch.full_like(zeros, max_extra_iat_sec)

        orig_hdr = torch.clamp(x_orig[:, self._i_hdr], min=0.0)
        hdr_max_cap = torch.maximum(orig_hdr, torch.full_like(orig_hdr, 60.0))
        hdr_cap = torch.where(
            is_tcp,
            torch.minimum(orig_hdr + max_extra_hdr_bytes * tcp, hdr_max_cap),
            orig_hdr,
        )
        lo_hdr = zeros
        hi_hdr = torch.clamp(hdr_cap - orig_hdr, min=0.0)

        lo_flags = []
        hi_flags = []
        max_f_delta = max_flag_frac_delta * tcp
        for idx_f in self._i_flags:
            f0 = torch.minimum(torch.clamp(x_orig[:, idx_f], min=0.0), tcp)
            lf = torch.where(is_tcp, -torch.minimum(f0, max_f_delta), zeros)
            hf = torch.where(is_tcp, torch.minimum(tcp - f0, max_f_delta), zeros)
            lo_flags.append(lf)
            hi_flags.append(hf)

        lo_list = [lo_mean, lo_min, lo_max, lo_std, lo_iat, lo_hdr, *lo_flags]
        hi_list = [hi_mean, hi_min, hi_max, hi_std, hi_iat, hi_hdr, *hi_flags]

        lo_cols = [lo_list[slot] if slot >= 0 else zeros for slot in self._bounds_slot]
        hi_cols = [hi_list[slot] if slot >= 0 else zeros for slot in self._bounds_slot]

        lo = torch.stack(lo_cols, dim=-1)
        hi = torch.stack(hi_cols, dim=-1)
        mutable = (hi - lo) > 1e-6
        return lo, hi, mutable

    def feasible_delta_bounds(
        self,
        x_orig: torch.Tensor,
        budget_cfg: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_orig.dtype != torch.float32:
            raise TypeError(f"Expected float32 x_orig, got {x_orig.dtype}")
        b_mean, b_iat, b_hdr, b_flag = self._unpack_budget(budget_cfg)
        if x_orig.is_cuda and self._compile_cuda:
            if self._compiled_bounds_fn is None:
                try:
                    self._compiled_bounds_fn = torch.compile(self._feasible_bounds_tensors, dynamic=True)
                except Exception:
                    self._compiled_bounds_fn = None
            if self._compiled_bounds_fn is not None:
                try:
                    return self._compiled_bounds_fn(x_orig, b_mean, b_iat, b_hdr, b_flag)
                except Exception:
                    self._compiled_bounds_fn = None

        return self._feasible_bounds_tensors(x_orig, b_mean, b_iat, b_hdr, b_flag)

    def check_satisfaction(self, df: pd.DataFrame) -> dict[str, float]:
        """Verify all 8 CIC-IoT-2023 analytical & Bhatia-Davis invariants."""
        rtol = float(self.spec.tolerances.get("rtol", 1e-3))
        atol = float(self.spec.tolerances.get("atol", 1e-2))

        def close(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.isclose(a, b, rtol=rtol, atol=atol)

        def le(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            tol = atol + rtol * np.maximum(np.abs(a), np.abs(b))
            return a <= (b + tol)

        def get(name: str) -> np.ndarray:
            return df[name].to_numpy(dtype=np.float64)

        mn = get("min_packet_size")
        mx = get("max_packet_size")
        avg = get("mean_packet_size")
        std = get("std_packet_size")
        var = get("packet_size_variance")
        hdr = get("header_length")
        iat = get("inter_arrival_time")
        rate = get("rate")
        tcp = get("tcp")
        f_mat = np.column_stack([get(n) for n in self._flag_names])

        checks: dict[str, np.ndarray] = {}
        checks["min_le_mean_le_max"] = le(mn, avg) & le(avg, mx) & (mn >= -atol)
        bd_bound = (10.0 / 9.0) * np.maximum(0.0, (mx - avg) * (avg - mn))
        checks["bhatia_davis_sample_var_10_9"] = le(var, bd_bound)
        checks["var_eq_std_sq"] = close(var, std ** 2)
        checks["header_len_bounds"] = (hdr >= -atol) & le(hdr, 60.0)
        checks["iat_rate_nonneg_finite"] = (iat >= -atol) & (rate >= -atol) & np.isfinite(iat) & np.isfinite(rate)
        checks["flags_in_0_1"] = np.all((f_mat >= -1e-4) & (f_mat <= 1.0 + 1e-4), axis=1)
        checks["flags_le_tcp"] = np.all(f_mat <= (tcp[:, None] + 1e-3), axis=1)
        checks["non_tcp_zero_flags"] = np.where(tcp <= 1e-4, np.all(np.abs(f_mat) <= 1e-4, axis=1), True)

        results: dict[str, float] = {k: float(np.mean(v)) for k, v in checks.items()}
        all_ok = np.ones(len(df), dtype=bool)
        for v in checks.values():
            all_ok &= v
        results["overall_all_rules_pass_rate"] = float(np.mean(all_ok))
        return results
