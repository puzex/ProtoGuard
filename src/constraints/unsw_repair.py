"""UNSW-NB15 (Argus/Bro) physical-unit Constraint Repair Operator & satisfaction checker."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.constraints.fd_dag import FDDAGSpec


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _ste_floor(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.floor(x) - x).detach()


def _safe_div(num: torch.Tensor, denom: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    cond = denom > 0.0
    safe_d = torch.where(cond, denom, torch.ones_like(denom))
    return torch.where(cond, num / safe_d, fallback)


class UNSWConstraintRepairOperator:
    """UNSW-NB15 physical-unit constraint repair operator compatible with ConstraintRepairOperator API."""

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

        self._mtu = float(spec.extractor.get("mtu_bytes", 1500.0))

        idx = self.idx
        self._i_dur = int(idx["dur"])
        self._i_spkts = int(idx["spkts"])
        self._i_dpkts = int(idx["dpkts"])
        self._i_sbytes = int(idx["sbytes"])
        self._i_dbytes = int(idx["dbytes"])
        self._i_rate = int(idx["rate"])
        self._i_sload = int(idx["sload"])
        self._i_dload = int(idx["dload"])
        self._i_sloss = int(idx["sloss"])
        self._i_sinpkt = int(idx["sinpkt"])
        self._i_sjit = int(idx["sjit"])
        self._i_smean = int(idx["smean"])

        updated_names = [
            "dur",
            "spkts",
            "sbytes",
            "rate",
            "sload",
            "dload",
            "sloss",
            "sinpkt",
            "sjit",
            "smean",
        ]
        upd_slot = {name: slot for slot, name in enumerate(updated_names)}
        self._col_sources: tuple[tuple[bool, int], ...] = tuple(
            (True, upd_slot[name]) if name in upd_slot else (False, i)
            for i, name in enumerate(spec.feature_names)
        )

        bounds_cols = (
            self._i_dur,
            self._i_spkts,
            self._i_sbytes,
            self._i_sloss,
            self._i_sinpkt,
            self._i_sjit,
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
            float(budget.get("max_extra_fwd_pkts", 10.0)),
            float(budget.get("max_extra_fwd_pkt_ratio", 0.5)),
            float(budget.get("max_extra_fwd_bytes", 4096.0)),
            float(budget.get("max_extra_delay_sec", 10.0)),
        )

    def _repair_tensors(
        self,
        x_orig: torch.Tensor,
        delta: torch.Tensor,
        max_extra_pkts_abs: float,
        max_extra_pkt_ratio: float,
        max_extra_bytes: float,
        max_extra_delay_sec: float,
    ) -> torch.Tensor:
        zeros = torch.zeros_like(x_orig[:, 0])
        ones = torch.ones_like(x_orig[:, 0])

        dpkts = torch.clamp(torch.round(x_orig[:, self._i_dpkts]), min=0.0)
        dbytes = torch.clamp(torch.round(x_orig[:, self._i_dbytes]), min=0.0)

        # 1. spkts >= 1 integer STE
        spkts0 = torch.clamp(torch.round(x_orig[:, self._i_spkts]), min=1.0)
        pkt_cap_ratio = torch.maximum(ones, torch.floor(max_extra_pkt_ratio * spkts0))
        max_extra_pkts = torch.minimum(torch.full_like(spkts0, max_extra_pkts_abs), pkt_cap_ratio)
        d_spkts = torch.minimum(_ste_round(torch.clamp(delta[:, self._i_spkts], min=0.0)), max_extra_pkts)
        spkts = spkts0 + d_spkts

        # 2. sbytes integer STE
        sbytes0 = torch.clamp(torch.round(x_orig[:, self._i_sbytes]), min=1.0)
        orig_smean = torch.clamp(x_orig[:, self._i_smean], min=0.0)
        eff_mtu = torch.maximum(torch.full_like(spkts0, self._mtu), orig_smean)
        max_tot_bytes = torch.maximum(sbytes0, spkts * eff_mtu)
        bytes_cap = torch.minimum(
            torch.full_like(sbytes0, max_extra_bytes),
            torch.clamp(max_tot_bytes - sbytes0, min=0.0),
        )
        d_sbytes = torch.minimum(_ste_round(torch.clamp(delta[:, self._i_sbytes], min=0.0)), bytes_cap)
        sbytes = sbytes0 + d_sbytes

        # 3. dur (seconds)
        dur0 = torch.clamp(x_orig[:, self._i_dur], min=0.0)
        d_dur = torch.clamp(delta[:, self._i_dur], min=0.0, max=max_extra_delay_sec)
        dur = dur0 + d_dur

        # 4. Bounded shape vars: sloss, sinpkt, sjit
        orig_sloss = torch.clamp(torch.round(x_orig[:, self._i_sloss]), min=0.0)
        sloss_cand = _ste_round(torch.clamp(orig_sloss + delta[:, self._i_sloss], min=0.0))
        sloss = torch.minimum(sloss_cand, spkts)

        orig_sinpkt = torch.clamp(x_orig[:, self._i_sinpkt], min=0.0)
        spkts_m1 = torch.clamp(spkts - 1.0, min=1.0)
        sinpkt_cap = torch.maximum(_safe_div(dur * 1000.0, spkts_m1, zeros), orig_sinpkt)
        sinpkt = torch.where(
            spkts > 1.0,
            torch.minimum(torch.clamp(orig_sinpkt + delta[:, self._i_sinpkt], min=0.0), sinpkt_cap),
            zeros,
        )

        orig_sjit = torch.clamp(x_orig[:, self._i_sjit], min=0.0)
        sjit_cap = torch.maximum(dur * 1000.0, orig_sjit)
        sjit = torch.where(
            spkts > 2.0,
            torch.minimum(torch.clamp(orig_sjit + delta[:, self._i_sjit], min=0.0), sjit_cap),
            zeros,
        )

        # 5. Deterministic Argus analytical features
        smean = _ste_floor(_safe_div(sbytes, spkts, zeros))
        rate = _safe_div(torch.clamp(spkts + dpkts - 1.0, min=0.0), dur, zeros)
        sload = torch.where(
            dur > 0.0,
            _safe_div(sbytes * torch.clamp(spkts - 1.0, min=0.0) * 8.0, spkts * dur, zeros),
            zeros,
        )
        dload = torch.where(
            (dur > 0.0) & (dpkts > 0.0),
            _safe_div(dbytes * torch.clamp(dpkts - 1.0, min=0.0) * 8.0, dpkts * dur, zeros),
            zeros,
        )

        updated_vals = [dur, spkts, sbytes, rate, sload, dload, sloss, sinpkt, sjit, smean]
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
                f"UNSWConstraintRepairOperator expects float32 tensors, got {x_orig.dtype} and {delta.dtype}"
            )
        if x_orig.ndim != 2 or delta.shape != x_orig.shape:
            raise ValueError(f"Expected matching 2-D tensors, got {x_orig.shape} and {delta.shape}")
        expected_dim = len(self.spec.feature_names)
        if x_orig.shape[1] != expected_dim:
            raise ValueError(f"Expected {expected_dim} features, got {x_orig.shape[1]}")

        b_pkts, b_ratio, b_bytes, b_delay = self._unpack_budget(budget_cfg)
        needs_grad = bool(torch.is_grad_enabled() and (x_orig.requires_grad or delta.requires_grad))

        if x_orig.is_cuda and self._compile_cuda:
            if needs_grad:
                if self._compiled_fn_grad is None:
                    try:
                        self._compiled_fn_grad = torch.compile(self._repair_tensors, dynamic=True)
                    except Exception:
                        self._compile_cuda = False
                        self._compiled_fn_grad = None
                if self._compiled_fn_grad is not None:
                    try:
                        return self._compiled_fn_grad(x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay)
                    except Exception:
                        self._compile_cuda = False
                        self._compiled_fn_grad = None
            else:
                if self._compiled_fn_nograd is None:
                    try:
                        self._compiled_fn_nograd = torch.compile(self._repair_tensors, dynamic=True)
                    except Exception:
                        self._compile_cuda = False
                        self._compiled_fn_nograd = None
                if self._compiled_fn_nograd is not None:
                    try:
                        with torch.no_grad():
                            return self._compiled_fn_nograd(
                                x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay
                            )
                    except Exception:
                        self._compile_cuda = False
                        self._compiled_fn_nograd = None

        if needs_grad:
            return self._repair_tensors(x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay)
        with torch.no_grad():
            return self._repair_tensors(x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay)

    def _feasible_bounds_tensors(
        self,
        x_orig: torch.Tensor,
        max_extra_pkts_abs: float,
        max_extra_pkt_ratio: float,
        max_extra_bytes: float,
        max_extra_delay_sec: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(x_orig[:, 0])
        ones = torch.ones_like(x_orig[:, 0])

        spkts0 = torch.clamp(torch.round(x_orig[:, self._i_spkts]), min=1.0)
        pkt_cap_ratio = torch.maximum(ones, torch.floor(max_extra_pkt_ratio * spkts0))
        max_extra_pkts = torch.minimum(torch.full_like(spkts0, max_extra_pkts_abs), pkt_cap_ratio)
        spkts_max = spkts0 + max_extra_pkts

        sbytes0 = torch.clamp(torch.round(x_orig[:, self._i_sbytes]), min=1.0)
        orig_smean = torch.clamp(x_orig[:, self._i_smean], min=0.0)
        eff_mtu = torch.maximum(torch.full_like(spkts0, self._mtu), orig_smean)
        max_tot_bytes = torch.maximum(sbytes0, spkts_max * eff_mtu)
        bytes_cap = torch.minimum(
            torch.full_like(sbytes0, max_extra_bytes),
            torch.clamp(max_tot_bytes - sbytes0, min=0.0),
        )

        dur0 = torch.clamp(x_orig[:, self._i_dur], min=0.0)
        dur_max = dur0 + max_extra_delay_sec

        hi_dur = torch.full_like(dur0, max_extra_delay_sec)
        hi_spkts = max_extra_pkts
        st_spkts = torch.where(max_extra_pkts >= 1.0, ones, zeros)
        hi_sbytes = bytes_cap
        st_sbytes = torch.where(bytes_cap >= 1.0, ones, zeros)

        col_sloss = x_orig[:, self._i_sloss]
        lo_sloss = torch.clamp(-col_sloss, max=0.0)
        hi_sloss = torch.clamp(spkts_max - col_sloss, min=0.0)
        st_sloss = torch.where(hi_sloss - lo_sloss >= 1.0, ones, zeros)

        col_sinpkt = x_orig[:, self._i_sinpkt]
        sinpkt_cap = torch.maximum(dur_max * 1000.0, torch.clamp(col_sinpkt, min=0.0))
        lo_sinpkt = torch.clamp(-col_sinpkt, max=0.0)
        hi_sinpkt = torch.where(
            spkts_max > 1.0, torch.clamp(sinpkt_cap - col_sinpkt, min=0.0), zeros
        )

        col_sjit = x_orig[:, self._i_sjit]
        sjit_cap = torch.maximum(dur_max * 1000.0, torch.clamp(col_sjit, min=0.0))
        lo_sjit = torch.clamp(-col_sjit, max=0.0)
        hi_sjit = torch.where(spkts_max > 2.0, torch.clamp(sjit_cap - col_sjit, min=0.0), zeros)

        lo_vals = [zeros, zeros, zeros, lo_sloss, lo_sinpkt, lo_sjit]
        hi_vals = [hi_dur, hi_spkts, hi_sbytes, hi_sloss, hi_sinpkt, hi_sjit]
        st_vals = [zeros, st_spkts, st_sbytes, st_sloss, zeros, zeros]

        lo = torch.stack([lo_vals[s] if s >= 0 else zeros for s in self._bounds_slot], dim=-1)
        hi = torch.stack([hi_vals[s] if s >= 0 else zeros for s in self._bounds_slot], dim=-1)
        min_step = torch.stack([st_vals[s] if s >= 0 else zeros for s in self._bounds_slot], dim=-1)
        return lo, hi, min_step

    @torch.no_grad()
    def feasible_delta_bounds(
        self,
        x_orig: torch.Tensor,
        budget_cfg: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_pkts, b_ratio, b_bytes, b_delay = self._unpack_budget(budget_cfg)
        if x_orig.is_cuda and self._compile_cuda:
            if self._compiled_bounds_fn is None:
                try:
                    self._compiled_bounds_fn = torch.compile(
                        self._feasible_bounds_tensors, dynamic=True
                    )
                except Exception:
                    self._compiled_bounds_fn = None
            if self._compiled_bounds_fn is not None:
                try:
                    return self._compiled_bounds_fn(x_orig, b_pkts, b_ratio, b_bytes, b_delay)
                except Exception:
                    self._compiled_bounds_fn = None
        return self._feasible_bounds_tensors(x_orig, b_pkts, b_ratio, b_bytes, b_delay)

    def check_satisfaction(self, df: pd.DataFrame) -> dict[str, float]:
        rtol = float(self.spec.tolerances.get("rtol", 1e-2))
        atol = float(self.spec.tolerances.get("atol", 1.0))

        def get(name: str) -> np.ndarray:
            return df[name].to_numpy(dtype=np.float64)

        dur = get("dur")
        spkts = get("spkts")
        dpkts = get("dpkts")
        sbytes = get("sbytes")
        dbytes = get("dbytes")
        rate = get("rate")
        sload = get("sload")
        dload = get("dload")
        smean = get("smean")
        dmean = get("dmean")
        tcprtt = get("tcprtt")
        synack = get("synack")
        ackdat = get("ackdat")

        pos = dur > 1e-9
        checks: dict[str, np.ndarray] = {}
        checks["spkts_ge_1"] = spkts >= (1.0 - 1e-3)
        checks["sbytes_ge_spkts"] = sbytes >= (spkts - 1e-3)
        checks["smean_argus_floor"] = np.isclose(
            smean, np.floor(sbytes / np.maximum(spkts, 1.0)), rtol=0.0, atol=1.0
        )
        checks["dmean_argus_floor"] = np.where(
            dpkts > 0.0,
            np.isclose(dmean, np.floor(dbytes / np.maximum(dpkts, 1.0)), rtol=0.0, atol=1.0),
            np.isclose(dmean, 0.0, atol=1e-3),
        )
        exp_rate = np.where(pos, np.maximum(spkts + dpkts - 1.0, 0.0) / np.where(pos, dur, 1.0), 0.0)
        checks["rate_argus_formula"] = np.where(pos, np.isclose(rate, exp_rate, rtol=rtol, atol=atol), True)

        exp_sload = np.where(
            pos,
            sbytes * np.maximum(spkts - 1.0, 0.0) / np.maximum(spkts, 1.0) * 8.0 / np.where(pos, dur, 1.0),
            0.0,
        )
        checks["sload_argus_formula"] = np.where(pos, np.isclose(sload, exp_sload, rtol=rtol, atol=atol), True)

        exp_dload = np.where(
            pos & (dpkts > 0.0),
            dbytes * np.maximum(dpkts - 1.0, 0.0) / np.maximum(dpkts, 1.0) * 8.0 / np.where(pos, dur, 1.0),
            0.0,
        )
        checks["dload_argus_formula"] = np.where(
            pos & (dpkts > 0.0),
            np.isclose(dload, exp_dload, rtol=rtol, atol=atol),
            True,
        )
        checks["tcprtt_sum"] = np.isclose(tcprtt, synack + ackdat, rtol=1e-3, atol=1e-4)
        checks["sloss_le_spkts"] = get("sloss") <= (spkts + 1e-3)
        checks["dloss_le_dpkts"] = get("dloss") <= (dpkts + 1e-3)

        results: dict[str, float] = {k: float(np.mean(v)) for k, v in checks.items()}
        all_ok = np.ones(len(df), dtype=bool)
        for v in checks.values():
            all_ok &= v
        results["overall_all_rules_pass_rate"] = float(np.mean(all_ok))
        return results
