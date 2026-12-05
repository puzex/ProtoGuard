"""Differentiable physical-unit Constraint Repair Operator & satisfaction checker."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.constraints.fd_dag import FDDAGSpec


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _ste_round_step(x: torch.Tensor, step: float) -> torch.Tensor:
    return x + (torch.round(x / step) * step - x).detach()


def _safe_div(
    num: torch.Tensor,
    denom: torch.Tensor,
    fallback: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    cond = denom > eps
    safe_denom = torch.where(cond, denom, torch.ones_like(denom))
    return torch.where(cond, num / safe_denom, fallback)


def _safe_sqrt(val: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    cond = val > eps
    safe_v = torch.where(cond, val, torch.ones_like(val))
    return torch.where(cond, torch.sqrt(safe_v), torch.zeros_like(val))


def _repair_stat_group(
    orig_min: torch.Tensor,
    orig_max: torch.Tensor,
    orig_std: torch.Tensor,
    d_min: torch.Tensor,
    d_max: torch.Tensor,
    d_std: torch.Tensor,
    n_obs: torch.Tensor,
    mean_val: torch.Tensor,
    max_upper: torch.Tensor,
    min_nonneg_only: bool = True,
    allow_min_decrease: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repair (min, max, std) with order and sample Bhatia-Davis n/(n-1) variance bound."""
    zeros = torch.zeros_like(mean_val)

    min_floor = zeros if min_nonneg_only else torch.full_like(mean_val, -float("inf"))
    if allow_min_decrease:
        cand_min = orig_min + d_min
    else:
        cand_min = orig_min + torch.clamp(d_min, min=0.0)
        min_floor = torch.maximum(min_floor, torch.minimum(orig_min, mean_val))
    min_n2 = torch.clamp(cand_min, min=min_floor, max=mean_val)

    low_max = mean_val if allow_min_decrease else torch.minimum(torch.maximum(mean_val, orig_max), max_upper)
    max_n2 = torch.clamp(orig_max + d_max, min=low_max, max=max_upper)

    # Sample variance Bhatia-Davis bound for denominator (n - 1), n >= 2
    n_minus_1 = n_obs - 1.0
    bd_factor = _safe_div(n_obs, n_minus_1, torch.ones_like(n_obs), eps=0.0)
    bd_var_max = bd_factor * torch.clamp((max_n2 - mean_val) * (mean_val - min_n2), min=0.0)
    std_max = _safe_sqrt(bd_var_max)
    std_n2 = torch.clamp(torch.clamp(orig_std + d_std, min=0.0), max=std_max)

    is_ge2 = n_obs >= 2.0
    is_eq1 = (n_obs >= 1.0) & (~is_ge2)

    out_min = torch.where(is_ge2, min_n2, torch.where(is_eq1, mean_val, zeros))
    out_max = torch.where(is_ge2, max_n2, torch.where(is_eq1, mean_val, zeros))
    out_std = torch.where(is_ge2, std_n2, zeros)
    return out_min, out_max, out_std


class ConstraintRepairOperator:
    """物理量纲约束修复算子。输入输出均为物理单位 Tensor (B, D)。"""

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

        # Precompute extractor scalar constants
        self._mtu = float(spec.extractor.get("mtu_bytes", 1500.0))
        self._ip_hdr = float(spec.extractor.get("ipv4_header_bytes", 20.0))
        self._tcp_min = float(spec.extractor.get("tcp_header_min", 20.0))
        self._tcp_max = float(spec.extractor.get("tcp_header_max", 60.0))
        self._udp_hdr = float(spec.extractor.get("udp_header_bytes", 8.0))
        self._max_payload_base = float(self._mtu - self._ip_hdr)

        # Precompute plain-int column indices for compile-friendly execution
        idx = self.idx
        self._i_proto = int(idx["Protocol"])
        self._i_nbwd = int(idx["Total Bwd packets"])
        self._i_sbwd = int(idx["Total Length of Bwd Packet"])
        self._i_minbwd = int(idx["Bwd Packet Length Min"])
        self._i_maxbwd = int(idx["Bwd Packet Length Max"])

        self._i_nfwd = int(idx["Total Fwd Packet"])
        self._i_sfwd = int(idx["Total Length of Fwd Packet"])
        self._i_fsegmin = int(idx["Fwd Seg Size Min"])
        self._i_fhdr = int(idx["Fwd Header Length"])
        self._i_factpkts = int(idx["Fwd Act Data Pkts"])
        self._i_dur = int(idx["Flow Duration"])
        self._i_fiattot = int(idx["Fwd IAT Total"])

        self._i_fmax = int(idx["Fwd Packet Length Max"])
        self._i_fmin = int(idx["Fwd Packet Length Min"])
        self._i_fstd = int(idx["Fwd Packet Length Std"])
        self._i_pstd = int(idx["Packet Length Std"])

        self._i_fiatmin = int(idx["Flow IAT Min"])
        self._i_fiatmax = int(idx["Flow IAT Max"])
        self._i_fiatstd = int(idx["Flow IAT Std"])
        self._i_fwdiatmin = int(idx["Fwd IAT Min"])
        self._i_fwdiatmax = int(idx["Fwd IAT Max"])
        self._i_fwdiatstd = int(idx["Fwd IAT Std"])

        self._i_subpkt = int(idx["Subflow Fwd Packets"])
        self._i_subbyt = int(idx["Subflow Fwd Bytes"])

        self._i_fbulk_bytes = int(idx["Fwd Bytes/Bulk Avg"])
        self._i_fbulk_pkts = int(idx["Fwd Packet/Bulk Avg"])
        self._i_fbulk_rate = int(idx["Fwd Bulk Rate Avg"])

        self._i_actmin = int(idx["Active Min"])
        self._i_actmax = int(idx["Active Max"])
        self._i_actmean = int(idx["Active Mean"])
        self._i_actstd = int(idx["Active Std"])

        self._i_idlmin = int(idx["Idle Min"])
        self._i_idlmax = int(idx["Idle Max"])
        self._i_idlmean = int(idx["Idle Mean"])
        self._i_idlstd = int(idx["Idle Std"])

        self._is_total_tcp_flow_time = "Total TCP Flow Time" in idx
        tcft_col = "Total TCP Flow Time" if self._is_total_tcp_flow_time else "Total Connection Flow Time"
        self._i_tcft = int(idx[tcft_col])

        self._has_retrans = (
            "Total TCP Retrans. Count" in idx
            and "Fwd TCP Retrans. Count" in idx
            and "Bwd TCP Retrans. Count" in idx
        )
        self._i_fwd_retrans = int(idx["Fwd TCP Retrans. Count"]) if self._has_retrans else 0
        self._i_bwd_retrans = int(idx["Bwd TCP Retrans. Count"]) if self._has_retrans else 0

        updated_names = [
            "Total Fwd Packet",
            "Total Length of Fwd Packet",
            "Fwd Seg Size Min",
            "Fwd Header Length",
            "Fwd Act Data Pkts",
            "Flow Duration",
            "Fwd IAT Total",
            "Fwd Packet Length Mean",
            "Fwd Segment Size Avg",
            "Fwd Packet Length Min",
            "Fwd Packet Length Max",
            "Fwd Packet Length Std",
            "Packet Length Min",
            "Packet Length Max",
            "Packet Length Mean",
            "Average Packet Size",
            "Packet Length Std",
            "Packet Length Variance",
            "Flow IAT Mean",
            "Flow IAT Min",
            "Flow IAT Max",
            "Flow IAT Std",
            "Fwd IAT Mean",
            "Fwd IAT Min",
            "Fwd IAT Max",
            "Fwd IAT Std",
            "Flow Bytes/s",
            "Flow Packets/s",
            "Fwd Packets/s",
            "Bwd Packets/s",
            "Down/Up Ratio",
            "Subflow Fwd Packets",
            "Subflow Fwd Bytes",
            "Fwd Bytes/Bulk Avg",
            "Fwd Packet/Bulk Avg",
            "Fwd Bulk Rate Avg",
            "Active Min",
            "Active Mean",
            "Active Max",
            "Active Std",
            "Idle Min",
            "Idle Mean",
            "Idle Max",
            "Idle Std",
            tcft_col,
        ]
        if self._has_retrans:
            updated_names.append("Total TCP Retrans. Count")

        upd_slot = {name: slot for slot, name in enumerate(updated_names)}
        self._col_sources: tuple[tuple[bool, int], ...] = tuple(
            (True, upd_slot[name]) if name in upd_slot else (False, i)
            for i, name in enumerate(spec.feature_names)
        )

        bounds_cols = (
            self._i_nfwd,
            self._i_sfwd,
            self._i_fsegmin,
            self._i_fhdr,
            self._i_factpkts,
            self._i_dur,
            self._i_fiattot,
            self._i_fmin,
            self._i_fmax,
            self._i_fstd,
            self._i_pstd,
            self._i_fiatmin,
            self._i_fiatmax,
            self._i_fiatstd,
            self._i_fwdiatmin,
            self._i_fwdiatmax,
            self._i_fwdiatstd,
            self._i_actmin,
            self._i_actmean,
            self._i_actmax,
            self._i_actstd,
            self._i_idlmin,
            self._i_idlmean,
            self._i_idlmax,
            self._i_idlstd,
            self._i_fbulk_pkts,
            self._i_fbulk_bytes,
            self._i_fbulk_rate,
        )
        bounds_slot_map = {col_idx: slot for slot, col_idx in enumerate(bounds_cols)}
        self._bounds_slot: tuple[int, ...] = tuple(
            bounds_slot_map.get(i, -1) for i in range(len(spec.feature_names))
        )

    def _get_budget(self, budget_cfg: dict[str, Any] | None) -> dict[str, float]:
        if budget_cfg is None:
            return self.default_budget
        merged = dict(self.default_budget)
        merged.update({k: float(v) for k, v in budget_cfg.items()})
        return merged

    def _unpack_budget(
        self, budget_cfg: dict[str, Any] | None
    ) -> tuple[float, float, float, float, float]:
        budget = self._get_budget(budget_cfg)
        return (
            float(budget.get("max_extra_fwd_pkts", 10.0)),
            float(budget.get("max_extra_fwd_pkt_ratio", 0.5)),
            float(budget.get("max_extra_fwd_bytes", 4096.0)),
            float(budget.get("max_extra_delay_us", 10_000_000.0)),
            float(budget.get("max_extra_hdr_bytes_per_pkt", 40.0)),
        )

    def _repair_tensors(
        self,
        x_orig: torch.Tensor,
        delta: torch.Tensor,
        max_extra_pkts_abs: float,
        max_extra_pkt_ratio: float,
        max_extra_bytes: float,
        max_extra_delay_us: float,
        max_extra_hdr_per_pkt: float,
    ) -> torch.Tensor:
        mtu = self._mtu
        ip_hdr = self._ip_hdr
        tcp_min = self._tcp_min
        tcp_max = self._tcp_max
        udp_hdr = self._udp_hdr

        zeros = torch.zeros_like(x_orig[:, 0])
        ones = torch.ones_like(x_orig[:, 0])

        proto = x_orig[:, self._i_proto]
        is_tcp = (proto - 6.0).abs() < 0.5
        is_udp = (proto - 17.0).abs() < 0.5

        # Frozen Bwd (F_env) quantities
        n_bwd = torch.clamp(torch.round(x_orig[:, self._i_nbwd]), min=0.0)
        s_bwd = torch.clamp(x_orig[:, self._i_sbwd], min=0.0)
        min_bwd = torch.clamp(x_orig[:, self._i_minbwd], min=0.0)
        max_bwd = torch.clamp(x_orig[:, self._i_maxbwd], min=0.0)

        # 1. Total Fwd Packet (non-negative integer STE)
        n_fwd0 = torch.clamp(torch.round(x_orig[:, self._i_nfwd]), min=0.0)
        pkt_cap_ratio = torch.maximum(ones, torch.floor(max_extra_pkt_ratio * n_fwd0))
        max_extra_pkts = torch.where(
            n_fwd0 > 0.0,
            torch.minimum(torch.full_like(n_fwd0, max_extra_pkts_abs), pkt_cap_ratio),
            zeros,
        )
        d_nfwd = _ste_round(torch.clamp(delta[:, self._i_nfwd], min=0.0))
        d_nfwd = torch.minimum(d_nfwd, max_extra_pkts)
        n_fwd = n_fwd0 + d_nfwd
        added_pkts = (n_fwd - n_fwd0) > 0.5

        # 2. Fwd Seg Size Min & Fwd Header Length (TCP 4-byte alignment + UDP 8B exact)
        orig_fmax_raw = torch.clamp(x_orig[:, self._i_fmax], min=0.0)
        seg_tcp_upper = torch.clamp(float(mtu - ip_hdr) - orig_fmax_raw, min=tcp_min, max=tcp_max)
        orig_seg_min = torch.clamp(x_orig[:, self._i_fsegmin], min=0.0)
        seg_tcp_cand = _ste_round_step(
            torch.clamp(
                orig_seg_min + torch.clamp(delta[:, self._i_fsegmin], min=0.0, max=40.0),
                min=tcp_min,
                max=tcp_max,
            ),
            4.0,
        )
        seg_tcp = torch.where(
            n_fwd > 0.0,
            torch.minimum(torch.clamp(seg_tcp_cand, min=tcp_min), seg_tcp_upper),
            zeros,
        )
        seg_udp = torch.where(n_fwd > 0.0, torch.full_like(n_fwd, udp_hdr), zeros)
        seg_min = torch.where(is_tcp, seg_tcp, torch.where(is_udp, seg_udp, orig_seg_min))

        orig_fhdr = torch.clamp(x_orig[:, self._i_fhdr], min=0.0)
        d_fhdr_raw = torch.clamp(delta[:, self._i_fhdr], min=0.0)
        fhdr_cap = n_fwd * max_extra_hdr_per_pkt
        fhdr_cand = _ste_round_step(orig_fhdr + torch.minimum(d_fhdr_raw, fhdr_cap), 4.0)
        fhdr_tcp_min = torch.maximum(orig_fhdr, n_fwd * seg_min)
        fhdr_tcp_min_aligned = torch.ceil(fhdr_tcp_min / 4.0) * 4.0
        fhdr_tcp_max = torch.maximum(fhdr_tcp_min_aligned, n_fwd * tcp_max)
        fhdr_tcp = torch.clamp(fhdr_cand, min=fhdr_tcp_min_aligned, max=fhdr_tcp_max)
        fhdr_udp = n_fwd * udp_hdr
        fhdr = torch.where(is_tcp, fhdr_tcp, torch.where(is_udp, fhdr_udp, orig_fhdr))

        # 3. IPv4 MTU payload cap & Total Length of Fwd Packet (TSO/LRO-safe)
        eff_hdr_min = torch.where(
            is_tcp,
            torch.clamp(seg_min, min=tcp_min, max=tcp_max),
            torch.where(is_udp, torch.full_like(seg_min, udp_hdr), torch.full_like(seg_min, tcp_min)),
        )
        max_pkt_payload = torch.clamp(float(mtu - ip_hdr) - eff_hdr_min, min=0.0)
        eff_max_pkt_payload = torch.maximum(max_pkt_payload, orig_fmax_raw)

        s_fwd0 = torch.clamp(torch.round(x_orig[:, self._i_sfwd]), min=0.0)
        max_total_fwd_bytes = torch.maximum(s_fwd0, n_fwd * eff_max_pkt_payload)
        extra_bytes_cap = torch.minimum(
            torch.full_like(s_fwd0, max_extra_bytes),
            torch.clamp(max_total_fwd_bytes - s_fwd0, min=0.0),
        )
        d_sfwd = _ste_round(torch.clamp(delta[:, self._i_sfwd], min=0.0))
        d_sfwd = torch.minimum(d_sfwd, extra_bytes_cap)
        s_fwd = s_fwd0 + d_sfwd

        # 4. Fwd Act Data Pkts (non-negative int STE bounded by n_fwd)
        orig_act_pkts = torch.clamp(torch.round(x_orig[:, self._i_factpkts]), min=0.0)
        act_cand = _ste_round(orig_act_pkts + torch.clamp(delta[:, self._i_factpkts], min=0.0))
        act_min = torch.where(s_fwd > 0.0, torch.maximum(orig_act_pkts, ones), zeros)
        act_max = torch.where(s_fwd > 0.0, n_fwd, zeros)
        act_min = torch.minimum(act_min, act_max)
        act_pkts = torch.clamp(act_cand, min=act_min, max=act_max)

        # 5. Flow Duration & Fwd IAT Total
        dur0 = torch.clamp(x_orig[:, self._i_dur], min=0.0)
        d_dur = torch.clamp(delta[:, self._i_dur], min=0.0, max=max_extra_delay_us)
        dur = dur0 + d_dur

        orig_fiattot = torch.clamp(x_orig[:, self._i_fiattot], min=0.0)
        fiattot_cand = orig_fiattot + torch.clamp(delta[:, self._i_fiattot], min=0.0, max=max_extra_delay_us)
        fiattot_low = torch.minimum(orig_fiattot, dur)
        fiattot_bounded = torch.clamp(fiattot_cand, min=fiattot_low, max=dur)
        fiattot = torch.where(
            n_fwd > 1.0,
            torch.where(n_bwd <= 0.0, dur, fiattot_bounded),
            zeros,
        )

        # 6. Fwd Packet Length Mean/Min/Max/Std (sample Bhatia-Davis)
        mean_fwd = _safe_div(s_fwd, n_fwd, zeros)
        fwd_len_upper = torch.maximum(eff_max_pkt_payload, mean_fwd)
        min_fwd_add, max_fwd_add, std_fwd_add = _repair_stat_group(
            orig_min=x_orig[:, self._i_fmin],
            orig_max=x_orig[:, self._i_fmax],
            orig_std=x_orig[:, self._i_fstd],
            d_min=delta[:, self._i_fmin],
            d_max=delta[:, self._i_fmax],
            d_std=delta[:, self._i_fstd],
            n_obs=n_fwd,
            mean_val=mean_fwd,
            max_upper=fwd_len_upper,
            min_nonneg_only=True,
            allow_min_decrease=True,
        )
        # When no packets were added, min_fwd cannot drop below orig_min (non-negative payload padding)
        min_fwd_no_add, max_fwd_no_add, std_fwd_no_add = _repair_stat_group(
            orig_min=x_orig[:, self._i_fmin],
            orig_max=x_orig[:, self._i_fmax],
            orig_std=x_orig[:, self._i_fstd],
            d_min=delta[:, self._i_fmin],
            d_max=delta[:, self._i_fmax],
            d_std=delta[:, self._i_fstd],
            n_obs=n_fwd,
            mean_val=mean_fwd,
            max_upper=fwd_len_upper,
            min_nonneg_only=True,
            allow_min_decrease=False,
        )
        min_fwd = torch.where(added_pkts, min_fwd_add, min_fwd_no_add)
        max_fwd = torch.where(added_pkts, max_fwd_add, max_fwd_no_add)
        std_fwd = torch.where(added_pkts, std_fwd_add, std_fwd_no_add)

        # 7. Total Packet Length stats
        n_tot = n_fwd + n_bwd
        s_tot = s_fwd + s_bwd
        pkt_min = torch.where(
            (n_fwd > 0.0) & (n_bwd > 0.0),
            torch.minimum(min_fwd, min_bwd),
            torch.where(n_fwd > 0.0, min_fwd, torch.where(n_bwd > 0.0, min_bwd, zeros)),
        )
        pkt_max = torch.where(
            (n_fwd > 0.0) & (n_bwd > 0.0),
            torch.maximum(max_fwd, max_bwd),
            torch.where(n_fwd > 0.0, max_fwd, torch.where(n_bwd > 0.0, max_bwd, zeros)),
        )
        pkt_mean = _safe_div(s_tot, n_tot, zeros)

        n_tot_m1 = n_tot - 1.0
        bd_tot_factor = _safe_div(n_tot, n_tot_m1, ones)
        bd_var_tot = bd_tot_factor * torch.clamp((pkt_max - pkt_mean) * (pkt_mean - pkt_min), min=0.0)
        std_tot_max = _safe_sqrt(bd_var_tot)
        pkt_std = torch.where(
            n_tot >= 2.0,
            torch.clamp(torch.clamp(x_orig[:, self._i_pstd] + delta[:, self._i_pstd], min=0.0), max=std_tot_max),
            zeros,
        )
        pkt_var = pkt_std * pkt_std

        # 8. Flow IAT & Fwd IAT stats
        n_fiat = torch.clamp(n_tot - 1.0, min=0.0)
        mean_fiat = _safe_div(dur, n_fiat, zeros)
        fiat_min, fiat_max, fiat_std = _repair_stat_group(
            orig_min=x_orig[:, self._i_fiatmin],
            orig_max=x_orig[:, self._i_fiatmax],
            orig_std=x_orig[:, self._i_fiatstd],
            d_min=delta[:, self._i_fiatmin],
            d_max=delta[:, self._i_fiatmax],
            d_std=delta[:, self._i_fiatstd],
            n_obs=n_fiat,
            mean_val=mean_fiat,
            max_upper=dur,
            min_nonneg_only=True,
            allow_min_decrease=True,
        )

        n_fwdiat = torch.clamp(n_fwd - 1.0, min=0.0)
        mean_fwdiat = _safe_div(fiattot, n_fwdiat, zeros)
        fwdiat_min, fwdiat_max, fwdiat_std = _repair_stat_group(
            orig_min=x_orig[:, self._i_fwdiatmin],
            orig_max=x_orig[:, self._i_fwdiatmax],
            orig_std=x_orig[:, self._i_fwdiatstd],
            d_min=delta[:, self._i_fwdiatmin],
            d_max=delta[:, self._i_fwdiatmax],
            d_std=delta[:, self._i_fwdiatstd],
            n_obs=n_fwdiat,
            mean_val=mean_fwdiat,
            max_upper=fiattot,
            min_nonneg_only=True,
            allow_min_decrease=True,
        )

        # 9. Rates with exact Engelen CICFlowMeter placeholders
        dur_sec = dur / 1.0e6
        flow_bytes_s = torch.where(
            dur > 0.0,
            _safe_div(s_tot, dur_sec, zeros),
            torch.full_like(dur, -1.0),
        )
        flow_pkts_s = torch.where(
            dur > 0.0,
            _safe_div(n_tot, dur_sec, zeros),
            torch.full_like(dur, -1.0),
        )
        fwd_pkts_s = torch.where(dur > 0.0, _safe_div(n_fwd, dur_sec, zeros), zeros)
        bwd_pkts_s = torch.where(dur > 0.0, _safe_div(n_bwd, dur_sec, zeros), zeros)

        down_up = _safe_div(n_bwd, n_fwd, zeros)

        # 10. Subflow Fwd consistency (compatible with CNS 2022 integer-division Subflow Packets)
        orig_sub_pkt = torch.clamp(x_orig[:, self._i_subpkt], min=0.0)
        orig_sub_byt = torch.clamp(x_orig[:, self._i_subbyt], min=0.0)
        subfl_fwd_pkts = torch.where(
            orig_sub_pkt > 0.0,
            orig_sub_pkt * _safe_div(n_fwd, n_fwd0, ones),
            zeros,
        )
        subfl_fwd_bytes = torch.where(
            orig_sub_byt > 0.0,
            orig_sub_byt * _safe_div(s_fwd, s_fwd0, ones),
            zeros,
        )

        # 11. Exact BasicFlow.java forward-bulk coupling + Active / Idle bounds
        fbulk_pkts_raw = torch.minimum(
            torch.clamp(x_orig[:, self._i_fbulk_pkts] + delta[:, self._i_fbulk_pkts], min=0.0),
            n_fwd,
        )
        fbulk_bytes_raw = torch.minimum(
            torch.clamp(x_orig[:, self._i_fbulk_bytes] + delta[:, self._i_fbulk_bytes], min=0.0),
            s_fwd,
        )
        has_bulk = (n_fwd >= 4.0) & (s_fwd >= 4.0) & (fbulk_pkts_raw >= 4.0) & (fbulk_bytes_raw >= 4.0)
        fbulk_pkts = torch.where(has_bulk, torch.minimum(fbulk_pkts_raw, fbulk_bytes_raw), zeros)
        has_bulk = has_bulk & (fbulk_pkts >= 4.0)
        fbulk_pkts = torch.where(has_bulk, fbulk_pkts, zeros)
        fbulk_bytes = torch.where(has_bulk, torch.clamp(fbulk_bytes_raw, min=fbulk_pkts, max=s_fwd), zeros)
        orig_fbulk_rate = torch.clamp(x_orig[:, self._i_fbulk_rate], min=0.0)
        fbulk_rate_cap = torch.maximum(
            orig_fbulk_rate,
            torch.minimum(fbulk_bytes * 1.0e6, torch.full_like(fbulk_bytes, 1.0e9)),
        )
        fbulk_rate = torch.where(
            has_bulk,
            torch.minimum(
                torch.clamp(x_orig[:, self._i_fbulk_rate] + delta[:, self._i_fbulk_rate], min=0.0),
                fbulk_rate_cap,
            ),
            zeros,
        )

        act_min = torch.minimum(
            torch.clamp(x_orig[:, self._i_actmin] + delta[:, self._i_actmin], min=0.0),
            dur,
        )
        act_max = torch.clamp(x_orig[:, self._i_actmax] + delta[:, self._i_actmax], min=act_min, max=dur)
        act_mean = torch.clamp(x_orig[:, self._i_actmean] + delta[:, self._i_actmean], min=act_min, max=act_max)
        act_std = torch.where(
            act_max > act_min,
            torch.clamp(x_orig[:, self._i_actstd] + delta[:, self._i_actstd], min=0.0),
            zeros,
        )

        idl_min = torch.minimum(
            torch.clamp(x_orig[:, self._i_idlmin] + delta[:, self._i_idlmin], min=0.0),
            dur,
        )
        idl_max = torch.clamp(x_orig[:, self._i_idlmax] + delta[:, self._i_idlmax], min=idl_min, max=dur)
        idl_mean = torch.clamp(x_orig[:, self._i_idlmean] + delta[:, self._i_idlmean], min=idl_min, max=idl_max)
        idl_std = torch.where(
            idl_max > idl_min,
            torch.clamp(x_orig[:, self._i_idlstd] + delta[:, self._i_idlstd], min=0.0),
            zeros,
        )

        # 12. Optional retransmission sum and TCP/Connection flow time
        orig_tcft = torch.clamp(x_orig[:, self._i_tcft], min=0.0)
        if self._is_total_tcp_flow_time:
            tcft = torch.where(is_tcp, torch.maximum(orig_tcft + (dur - dur0), dur), zeros)
        else:
            tcft = torch.maximum(orig_tcft + (dur - dur0), dur)

        updated_vals: list[torch.Tensor] = [
            n_fwd,
            s_fwd,
            seg_min,
            fhdr,
            act_pkts,
            dur,
            fiattot,
            mean_fwd,
            mean_fwd,
            min_fwd,
            max_fwd,
            std_fwd,
            pkt_min,
            pkt_max,
            pkt_mean,
            pkt_mean,
            pkt_std,
            pkt_var,
            mean_fiat,
            fiat_min,
            fiat_max,
            fiat_std,
            mean_fwdiat,
            fwdiat_min,
            fwdiat_max,
            fwdiat_std,
            flow_bytes_s,
            flow_pkts_s,
            fwd_pkts_s,
            bwd_pkts_s,
            down_up,
            subfl_fwd_pkts,
            subfl_fwd_bytes,
            fbulk_bytes,
            fbulk_pkts,
            fbulk_rate,
            act_min,
            act_mean,
            act_max,
            act_std,
            idl_min,
            idl_mean,
            idl_max,
            idl_std,
            tcft,
        ]
        if self._has_retrans:
            updated_vals.append(x_orig[:, self._i_fwd_retrans] + x_orig[:, self._i_bwd_retrans])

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
        """返回合法扰动后样本 x_adv = x_orig + delta_repaired，整数列前向取整、反向 STE。"""
        if x_orig.dtype != torch.float32 or delta.dtype != torch.float32:
            raise TypeError(
                f"ConstraintRepairOperator expects float32 tensors, got {x_orig.dtype} and {delta.dtype}"
            )
        if x_orig.ndim != 2 or delta.shape != x_orig.shape:
            raise ValueError(f"Expected matching 2-D tensors, got {x_orig.shape} and {delta.shape}")
        expected_dim = len(self.spec.feature_names)
        if x_orig.shape[1] != expected_dim:
            raise ValueError(f"Expected {expected_dim} features, got {x_orig.shape[1]}")

        b_pkts, b_ratio, b_bytes, b_delay, b_hdr = self._unpack_budget(budget_cfg)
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
                        return self._compiled_fn_grad(x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay, b_hdr)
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
                                x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay, b_hdr
                            )
                    except Exception:
                        self._compile_cuda = False
                        self._compiled_fn_nograd = None

        if needs_grad:
            return self._repair_tensors(x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay, b_hdr)
        with torch.no_grad():
            return self._repair_tensors(x_orig, delta, b_pkts, b_ratio, b_bytes, b_delay, b_hdr)

    def _feasible_bounds_tensors(
        self,
        x_orig: torch.Tensor,
        max_extra_pkts_abs: float,
        max_extra_pkt_ratio: float,
        max_extra_bytes: float,
        max_extra_delay_us: float,
        max_extra_hdr_per_pkt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(x_orig[:, 0])
        ones = torch.ones_like(x_orig[:, 0])

        proto = x_orig[:, self._i_proto]
        is_tcp = (proto - 6.0).abs() < 0.5
        is_udp = (proto - 17.0).abs() < 0.5

        n_fwd0 = torch.clamp(torch.round(x_orig[:, self._i_nfwd]), min=0.0)
        pkt_cap_ratio = torch.maximum(ones, torch.floor(max_extra_pkt_ratio * n_fwd0))
        max_extra_pkts = torch.where(
            n_fwd0 > 0.0,
            torch.minimum(torch.full_like(n_fwd0, max_extra_pkts_abs), pkt_cap_ratio),
            zeros,
        )
        n_fwd_max = n_fwd0 + max_extra_pkts

        orig_fmax_raw = torch.clamp(x_orig[:, self._i_fmax], min=0.0)
        max_bwd = torch.clamp(x_orig[:, self._i_maxbwd], min=0.0)
        seg_tcp_upper = torch.clamp(
            float(self._mtu - self._ip_hdr) - orig_fmax_raw,
            min=self._tcp_min,
            max=self._tcp_max,
        )
        orig_seg_min = torch.clamp(x_orig[:, self._i_fsegmin], min=0.0)
        eff_hdr_min = torch.where(
            is_tcp,
            torch.clamp(orig_seg_min, min=self._tcp_min, max=self._tcp_max),
            torch.where(
                is_udp,
                torch.full_like(n_fwd0, self._udp_hdr),
                torch.full_like(n_fwd0, self._tcp_min),
            ),
        )
        max_pkt_payload = torch.clamp(float(self._mtu - self._ip_hdr) - eff_hdr_min, min=0.0)
        eff_max_pkt_payload = torch.maximum(max_pkt_payload, orig_fmax_raw)

        s_fwd0 = torch.clamp(torch.round(x_orig[:, self._i_sfwd]), min=0.0)
        max_total_fwd_bytes = torch.maximum(s_fwd0, n_fwd_max * eff_max_pkt_payload)
        extra_bytes_cap = torch.minimum(
            torch.full_like(s_fwd0, max_extra_bytes),
            torch.clamp(max_total_fwd_bytes - s_fwd0, min=0.0),
        )
        s_fwd_max = s_fwd0 + extra_bytes_cap

        dur0 = torch.clamp(x_orig[:, self._i_dur], min=0.0)
        dur_max = dur0 + max_extra_delay_us
        orig_act_pkts = torch.clamp(torch.round(x_orig[:, self._i_factpkts]), min=0.0)

        # Monotonic primitives
        hi_nfwd = max_extra_pkts
        st_nfwd = torch.where(max_extra_pkts >= 1.0, ones, zeros)

        hi_sfwd = extra_bytes_cap
        st_sfwd = torch.where(extra_bytes_cap >= 1.0, ones, zeros)

        hi_seg = torch.where(
            is_tcp & (n_fwd_max > 0.0),
            torch.clamp(seg_tcp_upper - orig_seg_min, min=0.0, max=40.0),
            zeros,
        )
        st_seg = torch.where(hi_seg >= 4.0, torch.full_like(hi_seg, 4.0), zeros)

        hi_hdr = torch.where(
            is_tcp,
            n_fwd_max * max_extra_hdr_per_pkt,
            torch.where(is_udp, max_extra_pkts * self._udp_hdr, zeros),
        )
        st_hdr = torch.where(
            is_tcp & (hi_hdr >= 4.0),
            torch.full_like(hi_hdr, 4.0),
            torch.where(
                is_udp & (hi_hdr >= self._udp_hdr),
                torch.full_like(hi_hdr, self._udp_hdr),
                zeros,
            ),
        )

        hi_act = torch.where(
            s_fwd_max > 0.0,
            torch.clamp(n_fwd_max - orig_act_pkts, min=0.0),
            zeros,
        )
        st_act = torch.where(hi_act >= 1.0, ones, zeros)

        hi_dur = torch.full_like(n_fwd0, max_extra_delay_us)
        hi_fiattot = torch.where(n_fwd_max > 1.0, hi_dur, zeros)

        # Bounded shape variables
        can_decrease_fmin = max_extra_pkts >= 1.0
        lo_fmin = torch.where(
            can_decrease_fmin, torch.clamp(-x_orig[:, self._i_fmin], max=0.0), zeros
        )
        hi_fmin = torch.clamp(eff_max_pkt_payload - x_orig[:, self._i_fmin], min=0.0)

        lo_fmax = torch.clamp(-x_orig[:, self._i_fmax], max=0.0)
        hi_fmax = torch.clamp(eff_max_pkt_payload - x_orig[:, self._i_fmax], min=0.0)

        lo_fstd = torch.clamp(-x_orig[:, self._i_fstd], max=0.0)
        hi_fstd = torch.clamp(eff_max_pkt_payload - x_orig[:, self._i_fstd], min=0.0)

        col_pstd = x_orig[:, self._i_pstd]
        pkt_max_upper = torch.maximum(eff_max_pkt_payload, max_bwd)
        lo_pstd = torch.clamp(-col_pstd, max=0.0)
        hi_pstd = torch.clamp(pkt_max_upper - col_pstd, min=0.0)

        time_cols = (
            self._i_fiatmin,
            self._i_fiatmax,
            self._i_fiatstd,
            self._i_fwdiatmin,
            self._i_fwdiatmax,
            self._i_fwdiatstd,
            self._i_actmin,
            self._i_actmean,
            self._i_actmax,
            self._i_actstd,
            self._i_idlmin,
            self._i_idlmean,
            self._i_idlmax,
            self._i_idlstd,
        )
        lo_time = [torch.clamp(-x_orig[:, c], max=0.0) for c in time_cols]
        hi_time = [torch.clamp(dur_max - x_orig[:, c], min=0.0) for c in time_cols]

        # Forward bulk coupling bounds
        bulk_possible = (n_fwd_max >= 4.0) & (s_fwd_max >= 4.0)

        col_bp = x_orig[:, self._i_fbulk_pkts]
        lo_bp = torch.clamp(-col_bp, max=0.0)
        hi_bp = torch.where(bulk_possible, torch.clamp(n_fwd_max - col_bp, min=0.0), zeros)
        st_bp = torch.where(bulk_possible & (hi_bp >= 4.0), torch.full_like(hi_bp, 4.0), zeros)

        col_bb = x_orig[:, self._i_fbulk_bytes]
        lo_bb = torch.clamp(-col_bb, max=0.0)
        hi_bb = torch.where(bulk_possible, torch.clamp(s_fwd_max - col_bb, min=0.0), zeros)
        st_bb = torch.where(bulk_possible & (hi_bb >= 4.0), torch.full_like(hi_bb, 4.0), zeros)

        col_br = x_orig[:, self._i_fbulk_rate]
        orig_br = torch.clamp(col_br, min=0.0)
        rate_hi = torch.maximum(
            orig_br,
            torch.minimum(s_fwd_max * 1.0e4, torch.full_like(s_fwd_max, 1.0e9)),
        )
        lo_br = torch.clamp(-col_br, max=0.0)
        hi_br = torch.where(bulk_possible, torch.clamp(rate_hi - col_br, min=0.0), zeros)

        lo_vals = [
            zeros, zeros, zeros, zeros, zeros, zeros, zeros,
            lo_fmin, lo_fmax, lo_fstd, lo_pstd,
            *lo_time,
            lo_bp, lo_bb, lo_br,
        ]
        hi_vals = [
            hi_nfwd, hi_sfwd, hi_seg, hi_hdr, hi_act, hi_dur, hi_fiattot,
            hi_fmin, hi_fmax, hi_fstd, hi_pstd,
            *hi_time,
            hi_bp, hi_bb, hi_br,
        ]
        st_vals = [
            st_nfwd, st_sfwd, st_seg, st_hdr, st_act, zeros, zeros,
            zeros, zeros, zeros, zeros,
            *(zeros for _ in time_cols),
            st_bp, st_bb, zeros,
        ]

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
        """Compute per-sample marginal feasible perturbation bounds (lo_delta, hi_delta, min_step) in C(x)."""
        if x_orig.dtype != torch.float32:
            raise TypeError(f"feasible_delta_bounds expects float32 tensor, got {x_orig.dtype}")
        if x_orig.ndim != 2 or x_orig.shape[1] != len(self.spec.feature_names):
            raise ValueError(
                f"Expected shape (B, {len(self.spec.feature_names)}), got {x_orig.shape}"
            )

        b_pkts, b_ratio, b_bytes, b_delay, b_hdr = self._unpack_budget(budget_cfg)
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
                    return self._compiled_bounds_fn(
                        x_orig, b_pkts, b_ratio, b_bytes, b_delay, b_hdr
                    )
                except Exception:
                    self._compiled_bounds_fn = None

        return self._feasible_bounds_tensors(x_orig, b_pkts, b_ratio, b_bytes, b_delay, b_hdr)

    def check_satisfaction(self, df: pd.DataFrame) -> dict[str, float]:
        """在修复前核验干净数据对每条解析公式与提取器匹配方差界的满足率。"""
        rtol = float(self.spec.tolerances.get("rtol", 1e-3))
        atol = float(self.spec.tolerances.get("atol", 1e-2))

        def close(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.isclose(a, b, rtol=rtol, atol=atol)

        def le(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            tol = atol + rtol * np.maximum(np.abs(a), np.abs(b))
            return a <= (b + tol)

        def get(name: str) -> np.ndarray:
            return df[name].to_numpy(dtype=np.float64)

        proto = get("Protocol")
        is_tcp = np.abs(proto - 6.0) < 0.5
        is_udp = np.abs(proto - 17.0) < 0.5

        n_fwd = get("Total Fwd Packet")
        n_bwd = get("Total Bwd packets")
        n_tot = n_fwd + n_bwd
        s_fwd = get("Total Length of Fwd Packet")
        s_bwd = get("Total Length of Bwd Packet")
        s_tot = s_fwd + s_bwd
        dur = get("Flow Duration")

        mean_fwd = get("Fwd Packet Length Mean")
        min_fwd = get("Fwd Packet Length Min")
        max_fwd = get("Fwd Packet Length Max")
        std_fwd = get("Fwd Packet Length Std")

        mean_bwd = get("Bwd Packet Length Mean")
        min_bwd = get("Bwd Packet Length Min")
        max_bwd = get("Bwd Packet Length Max")
        std_bwd = get("Bwd Packet Length Std")

        pkt_min = get("Packet Length Min")
        pkt_max = get("Packet Length Max")
        pkt_mean = get("Packet Length Mean")
        pkt_std = get("Packet Length Std")
        pkt_var = get("Packet Length Variance")

        fiat_mean = get("Flow IAT Mean")
        fiat_min = get("Flow IAT Min")
        fiat_max = get("Flow IAT Max")
        fiat_std = get("Flow IAT Std")

        fwdiat_tot = get("Fwd IAT Total")
        fwdiat_mean = get("Fwd IAT Mean")
        fwdiat_min = get("Fwd IAT Min")
        fwdiat_max = get("Fwd IAT Max")
        fwdiat_std = get("Fwd IAT Std")

        bwdiat_tot = get("Bwd IAT Total")
        bwdiat_mean = get("Bwd IAT Mean")
        bwdiat_min = get("Bwd IAT Min")
        bwdiat_max = get("Bwd IAT Max")
        bwdiat_std = get("Bwd IAT Std")

        checks: dict[str, np.ndarray] = {}

        # 1. Exact analytical identities from BasicFlow.dumpFlowBasedFeaturesEx()
        exp_mean_fwd = np.where(n_fwd > 0, s_fwd / np.where(n_fwd > 0, n_fwd, 1.0), 0.0)
        checks["fwd_pkt_len_mean"] = close(mean_fwd, exp_mean_fwd)
        checks["fwd_seg_size_avg"] = close(get("Fwd Segment Size Avg"), mean_fwd)

        exp_mean_bwd = np.where(n_bwd > 0, s_bwd / np.where(n_bwd > 0, n_bwd, 1.0), 0.0)
        checks["bwd_pkt_len_mean"] = close(mean_bwd, exp_mean_bwd)
        checks["bwd_seg_size_avg"] = close(get("Bwd Segment Size Avg"), mean_bwd)

        exp_pkt_mean = np.where(n_tot > 0, s_tot / np.where(n_tot > 0, n_tot, 1.0), 0.0)
        checks["pkt_len_mean"] = close(pkt_mean, exp_pkt_mean)
        checks["avg_pkt_size"] = close(get("Average Packet Size"), pkt_mean)
        checks["pkt_len_var_eq_std_sq"] = close(pkt_var, pkt_std ** 2)

        exp_pkt_min = np.where(
            (n_fwd > 0) & (n_bwd > 0),
            np.minimum(min_fwd, min_bwd),
            np.where(n_fwd > 0, min_fwd, np.where(n_bwd > 0, min_bwd, 0.0)),
        )
        exp_pkt_max = np.where(
            (n_fwd > 0) & (n_bwd > 0),
            np.maximum(max_fwd, max_bwd),
            np.where(n_fwd > 0, max_fwd, np.where(n_bwd > 0, max_bwd, 0.0)),
        )
        checks["pkt_len_min_consistency"] = close(pkt_min, exp_pkt_min)
        checks["pkt_len_max_consistency"] = close(pkt_max, exp_pkt_max)

        # 2. Order & Bhatia-Davis sample variance (n / (n - 1)) bounds
        def check_stat_group(
            prefix: str, n_obs: np.ndarray, lo: np.ndarray, mu: np.ndarray, hi: np.ndarray, sd: np.ndarray
        ) -> None:
            checks[f"{prefix}_order"] = np.where(n_obs > 0, le(lo, mu) & le(mu, hi), close(lo, 0.0) & close(mu, 0.0) & close(hi, 0.0))
            checks[f"{prefix}_n1_zero_std"] = np.where(n_obs <= 1, close(sd, 0.0), True)
            n_m1 = np.where(n_obs >= 2, n_obs - 1.0, 1.0)
            bd_var_bound = np.where(n_obs >= 2, (n_obs / n_m1) * np.maximum(0.0, (hi - mu) * (mu - lo)), 0.0)
            checks[f"{prefix}_bhatia_davis_sample_var"] = np.where(n_obs >= 2, le(sd ** 2, bd_var_bound), True)

        check_stat_group("fwd_len", n_fwd, min_fwd, mean_fwd, max_fwd, std_fwd)
        check_stat_group("bwd_len", n_bwd, min_bwd, mean_bwd, max_bwd, std_bwd)
        check_stat_group("tot_len", n_tot, pkt_min, pkt_mean, pkt_max, pkt_std)

        n_fiat = np.maximum(0.0, n_tot - 1.0)
        exp_fiat_mean = np.where(n_fiat > 0, dur / np.where(n_fiat > 0, n_fiat, 1.0), 0.0)
        checks["flow_iat_mean"] = close(fiat_mean, exp_fiat_mean)
        check_stat_group("flow_iat", n_fiat, fiat_min, fiat_mean, fiat_max, fiat_std)

        n_fwdiat = np.maximum(0.0, n_fwd - 1.0)
        exp_fwdiat_mean = np.where(n_fwdiat > 0, fwdiat_tot / np.where(n_fwdiat > 0, n_fwdiat, 1.0), 0.0)
        checks["fwd_iat_mean"] = close(fwdiat_mean, exp_fwdiat_mean)
        checks["fwd_iat_tot_le_dur"] = le(fwdiat_tot, dur)
        check_stat_group("fwd_iat", n_fwdiat, fwdiat_min, fwdiat_mean, fwdiat_max, fwdiat_std)

        n_bwdiat = np.maximum(0.0, n_bwd - 1.0)
        exp_bwdiat_mean = np.where(n_bwdiat > 0, bwdiat_tot / np.where(n_bwdiat > 0, n_bwdiat, 1.0), 0.0)
        checks["bwd_iat_mean"] = close(bwdiat_mean, exp_bwdiat_mean)
        checks["bwd_iat_tot_le_dur"] = le(bwdiat_tot, dur)
        check_stat_group("bwd_iat", n_bwdiat, bwdiat_min, bwdiat_mean, bwdiat_max, bwdiat_std)

        # 3. Rates and zero-duration placeholders
        dur_sec = dur / 1.0e6
        exp_fbs = np.where(dur > 0, s_tot / np.where(dur > 0, dur_sec, 1.0), -1.0)
        exp_fps = np.where(dur > 0, n_tot / np.where(dur > 0, dur_sec, 1.0), -1.0)
        exp_fwps = np.where(dur > 0, n_fwd / np.where(dur > 0, dur_sec, 1.0), 0.0)
        exp_bwps = np.where(dur > 0, n_bwd / np.where(dur > 0, dur_sec, 1.0), 0.0)
        checks["flow_bytes_per_sec"] = close(get("Flow Bytes/s"), exp_fbs)
        checks["flow_pkts_per_sec"] = close(get("Flow Packets/s"), exp_fps)
        checks["fwd_pkts_per_sec"] = close(get("Fwd Packets/s"), exp_fwps)
        checks["bwd_pkts_per_sec"] = close(get("Bwd Packets/s"), exp_bwps)

        exp_down_up = np.where(n_fwd > 0, n_bwd / np.where(n_fwd > 0, n_fwd, 1.0), 0.0)
        checks["down_up_ratio"] = close(get("Down/Up Ratio"), exp_down_up)

        # 4. Header 4-byte alignment, MTU payload cap, flags, retrans, TCFT
        fhdr = get("Fwd Header Length")
        fseg_min = get("Fwd Seg Size Min")
        checks["fwd_hdr_ge_pkts_x_seg_min"] = np.where(n_fwd > 0, le(n_fwd * fseg_min, fhdr), True)
        checks["tcp_fwd_hdr_4byte_aligned"] = np.where(is_tcp, np.abs(fhdr - np.round(fhdr / 4.0) * 4.0) <= 1e-2, True)

        mtu = float(self.spec.extractor.get("mtu_bytes", 1500.0))
        ip_hdr = float(self.spec.extractor.get("ipv4_header_bytes", 20.0))
        eff_hdr = np.where(is_tcp, np.clip(fseg_min, 20.0, 60.0), np.where(is_udp, 8.0, 20.0))
        max_payload = np.maximum(0.0, mtu - ip_hdr - eff_hdr)
        checks["fwd_pkt_max_le_ipv4_max"] = np.where(n_fwd > 0, le(max_fwd, 65535.0), True)
        info_mtu_1500 = np.where(n_fwd > 0, le(max_fwd, max_payload), True)

        checks["flag_sum_identities"] = (
            close(get("PSH Flag Count"), get("Fwd PSH Flags") + get("Bwd PSH Flags"))
            & close(get("URG Flag Count"), get("Fwd URG Flags") + get("Bwd URG Flags"))
            & close(get("RST Flag Count"), get("Fwd RST Flags") + get("Bwd RST Flags"))
        )

        if (
            "Total TCP Retrans. Count" in df.columns
            and "Fwd TCP Retrans. Count" in df.columns
            and "Bwd TCP Retrans. Count" in df.columns
        ):
            checks["total_tcp_retrans_sum"] = close(
                get("Total TCP Retrans. Count"),
                get("Fwd TCP Retrans. Count") + get("Bwd TCP Retrans. Count"),
            )

        if "Total TCP Flow Time" in df.columns:
            tcft_vals = get("Total TCP Flow Time")
            checks["tcft_tcp_consistency"] = np.where(is_tcp, le(dur, tcft_vals), close(tcft_vals, 0.0))
        elif "Total Connection Flow Time" in df.columns:
            checks["tcft_ge_flow_dur"] = le(dur, get("Total Connection Flow Time"))

        # Exact BasicFlow.java forward-bulk verification rules
        bp = get("Fwd Packet/Bulk Avg")
        bb = get("Fwd Bytes/Bulk Avg")
        br = get("Fwd Bulk Rate Avg")
        bp_pos = bp > atol
        bb_pos = bb > atol
        checks["fwd_bulk_pkts_bytes_cozero"] = bp_pos == bb_pos
        checks["fwd_bulk_pkts_ge4_le_nfwd"] = np.where(bp_pos, (bp >= 4.0 - atol) & le(bp, n_fwd), True)
        checks["fwd_bulk_bytes_bounds"] = np.where(bp_pos, le(bp, bb) & le(bb, s_fwd), close(bb, 0.0))
        checks["fwd_bulk_rate_zero_when_nobulk"] = np.where(~bp_pos, close(br, 0.0), True)

        results: dict[str, float] = {k: float(np.mean(v)) for k, v in checks.items()}
        all_ok = np.ones(len(df), dtype=bool)
        for v in checks.values():
            all_ok &= v
        results["overall_all_rules_pass_rate"] = float(np.mean(all_ok))
        results["info_fwd_pkt_max_le_mtu_1500"] = float(np.mean(info_mtu_1500))
        return results


def build_repair_operator(
    spec: FDDAGSpec,
    budget_cfg: dict[str, Any] | None = None,
    compile_cuda: bool = True,
) -> Any:
    """Instantiate dataset-matched repair operator from FD-DAG schema."""
    schema = str(spec.extractor.get("dataset_schema", ""))
    if schema == "unsw_nb15_42_features":
        from src.constraints.unsw_repair import UNSWConstraintRepairOperator

        return UNSWConstraintRepairOperator(spec, budget_cfg=budget_cfg, compile_cuda=compile_cuda)
    if schema == "ciciot2023_32_features":
        from src.constraints.ciciot2023_repair import CICIoT2023ConstraintRepairOperator

        return CICIoT2023ConstraintRepairOperator(spec, budget_cfg=budget_cfg, compile_cuda=compile_cuda)
    return ConstraintRepairOperator(spec, budget_cfg=budget_cfg, compile_cuda=compile_cuda)
