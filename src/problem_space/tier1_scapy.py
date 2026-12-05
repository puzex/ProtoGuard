"""Tier-1 offline Scapy Fwd-only PCAP rewriter and closed-loop CICFlowMeter evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scapy.all import IP, TCP, UDP, Padding, Raw, rdpcap, wrpcap

from src.constraints.fd_dag import FDDAGSpec
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.problem_space.cfm_wrapper import extract_pcap_to_df

META_5TUPLE_COLS = ("Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol")


def _packet_flow_key(pkt: Any) -> tuple[tuple[str, int, str, int, int], tuple[str, int, str, int, int]] | None:
    if IP not in pkt:
        return None
    ip_l = pkt[IP]
    proto = int(ip_l.proto)
    if TCP in pkt:
        sport = int(pkt[TCP].sport)
        dport = int(pkt[TCP].dport)
    elif UDP in pkt:
        sport = int(pkt[UDP].sport)
        dport = int(pkt[UDP].dport)
    else:
        return None
    fwd_5 = (str(ip_l.src), sport, str(ip_l.dst), dport, proto)
    rev_5 = (str(ip_l.dst), dport, str(ip_l.src), sport, proto)
    canon = (min(fwd_5, rev_5), max(fwd_5, rev_5))
    return fwd_5, canon


def canon_pair_from_5tuple(
    src_ip: str, src_port: int, dst_ip: str, dst_port: int, proto: int
) -> tuple[tuple[str, int, str, int, int], tuple[str, int, str, int, int]]:
    """Return ordered pair (min_5tuple, max_5tuple) matching _packet_flow_key."""
    fwd_5 = (str(src_ip).strip(), int(src_port), str(dst_ip).strip(), int(dst_port), int(proto))
    rev_5 = (str(dst_ip).strip(), int(dst_port), str(src_ip).strip(), int(src_port), int(proto))
    return (min(fwd_5, rev_5), max(fwd_5, rev_5))


def _recompute_checksums(pkt: Any) -> Any:
    while isinstance(pkt.lastlayer(), Padding) and pkt.lastlayer().underlayer is not None:
        pkt.lastlayer().underlayer.remove_payload()
    if IP in pkt:
        for attr in ("len", "chksum"):
            if hasattr(pkt[IP], attr):
                delattr(pkt[IP], attr)
    if TCP in pkt and hasattr(pkt[TCP], "chksum"):
        delattr(pkt[TCP], "chksum")
    if UDP in pkt:
        for attr in ("len", "chksum"):
            if hasattr(pkt[UDP], attr):
                delattr(pkt[UDP], attr)
    return pkt


def rewrite_pcap_fwd_only(
    in_pcap: str | Path,
    out_pcap: str | Path,
    delay_s_per_pkt: float = 0.05,
    pad_bytes_per_pkt: int = 0,
    extra_fwd_pkts: int = 0,
    mtu: int = 1500,
    per_flow_params: dict[tuple[Any, Any], tuple[float, int]] | None = None,
    max_flow_dur_s: float | None = None,
) -> dict[str, Any]:
    """Rewrite PCAP manipulating ONLY Fwd packets while preserving TCP seq/ack and Bwd causality."""
    pkts = rdpcap(str(in_pcap))
    if len(pkts) == 0:
        raise ValueError(f"Input PCAP is empty: {in_pcap}")

    # Track per-canonical-session state cleanly
    flows: dict[tuple[Any, Any], dict[str, Any]] = {}
    out_records: list[tuple[float, Any]] = []

    for idx, orig_pkt in enumerate(pkts):
        pkt = orig_pkt.copy()
        t_orig = float(orig_pkt.time)
        parsed = _packet_flow_key(pkt)
        if parsed is None:
            out_records.append((t_orig, pkt))
            continue

        dir_5, canon = parsed
        st = flows.get(canon)
        if st is None:
            st = {
                "fwd_5": dir_5,
                "fwd_count": 0,
                "cum_added_fwd_bytes": 0,
                "last_orig_t": t_orig,
                "last_new_t": t_orig,
                "last_fwd_new_t": t_orig,
                "orig_start_t": t_orig,
                "orig_end_t": t_orig,
                "new_start_t": t_orig,
                "new_end_t": t_orig,
                "orig_payload_bytes": 0,
                "added_pad_bytes": 0,
                "last_fwd_pkt": None,
                "fwd_next_seq": None,
                "fwd_last_ack": 0,
            }
            flows[canon] = st

        is_fwd = dir_5 == st["fwd_5"]
        orig_gap = max(0.0, t_orig - st["last_orig_t"])
        st["last_orig_t"] = t_orig
        st["orig_end_t"] = max(st["orig_end_t"], t_orig)

        if Raw in pkt:
            payload_bytes = bytes(pkt[Raw].load)
        else:
            payload_bytes = b""
        st["orig_payload_bytes"] += len(payload_bytes)

        if per_flow_params is not None and canon in per_flow_params:
            flow_delay_s, flow_pad_b = per_flow_params[canon]
        else:
            flow_delay_s, flow_pad_b = float(delay_s_per_pkt), int(pad_bytes_per_pkt)

        if is_fwd:
            # Causal shift forward by flow_delay_s * fwd_idx (after first Fwd packet)
            if st["fwd_count"] == 0:
                t_new = t_orig
                st["orig_start_t"] = t_orig
                st["new_start_t"] = t_new
            else:
                raw_t_new = max(st["last_new_t"] + orig_gap, t_orig + st["fwd_count"] * float(flow_delay_s))
                if max_flow_dur_s is not None:
                    t_cap = st["new_start_t"] + float(max_flow_dur_s)
                    t_new = min(raw_t_new, max(st["last_new_t"] + orig_gap, t_cap))
                else:
                    t_new = raw_t_new
            st["fwd_count"] += 1
            st["last_fwd_new_t"] = t_new

            if TCP in pkt:
                pkt[TCP].seq = (int(pkt[TCP].seq) + st["cum_added_fwd_bytes"]) & 0xFFFFFFFF

            # Safe Fwd payload padding respecting MTU on Fwd segments (only payload-carrying TCP/UDP)
            added_here = 0
            if int(flow_pad_b) > 0:
                ip_hdr_bytes = int(pkt[IP].ihl) * 4 if getattr(pkt[IP], "ihl", None) else 20
                if TCP in pkt:
                    l4_hdr_bytes = int(pkt[TCP].dataofs) * 4 if getattr(pkt[TCP], "dataofs", None) else 20
                    flags_int = int(pkt[TCP].flags)
                    can_pad = (len(payload_bytes) > 0) and ((flags_int & 0x07) == 0)
                elif UDP in pkt:
                    l4_hdr_bytes = 8
                    can_pad = len(payload_bytes) > 0
                else:
                    l4_hdr_bytes = 20
                    can_pad = False

                if can_pad:
                    cur_ip_len = ip_hdr_bytes + l4_hdr_bytes + len(payload_bytes)
                    room = max(0, int(mtu) - cur_ip_len)
                    added_here = min(int(flow_pad_b), room)
                    if added_here > 0:
                        new_payload = payload_bytes + (b"\x00" * added_here)
                        if Raw in pkt:
                            pkt[Raw].load = new_payload
                        else:
                            pkt = pkt / Raw(load=new_payload)
                        st["cum_added_fwd_bytes"] += added_here
                        st["added_pad_bytes"] += added_here

            if TCP in pkt:
                end_seq = (int(pkt[TCP].seq) + len(payload_bytes) + added_here) & 0xFFFFFFFF
                st["fwd_next_seq"] = end_seq
                st["fwd_last_ack"] = int(pkt[TCP].ack)
            st["last_fwd_pkt"] = pkt.copy()
        else:
            # Bwd response: NEVER rewrite Bwd payload/headers; only maintain causal arrival after trigger Fwd pkt
            t_new = max(st["last_fwd_new_t"] + max(orig_gap, 1e-6), st["last_new_t"] + orig_gap)
            if TCP in pkt:
                pkt[TCP].ack = (int(pkt[TCP].ack) + st["cum_added_fwd_bytes"]) & 0xFFFFFFFF

        st["last_new_t"] = t_new
        st["new_end_t"] = max(st["new_end_t"], t_new)
        _recompute_checksums(pkt)
        pkt = pkt.__class__(bytes(pkt))
        pkt.time = t_new
        out_records.append((t_new, pkt))

    # Optional trailing Fwd keepalive/padding packets per flow
    if extra_fwd_pkts > 0:
        for canon, st in flows.items():
            tmpl = st.get("last_fwd_pkt")
            if tmpl is None or TCP not in tmpl:
                continue
            for k in range(int(extra_fwd_pkts)):
                epkt = tmpl.copy()
                if Raw in epkt:
                    epkt[Raw].load = b""
                extra_payload = b"\x00" * min(max(1, int(pad_bytes_per_pkt or 64)), 64)
                epkt = epkt / Raw(load=extra_payload)
                epkt[TCP].flags = "PA"
                if st["fwd_next_seq"] is not None:
                    epkt[TCP].seq = st["fwd_next_seq"]
                    st["fwd_next_seq"] = (st["fwd_next_seq"] + len(extra_payload)) & 0xFFFFFFFF
                if st["fwd_last_ack"]:
                    epkt[TCP].ack = st["fwd_last_ack"]
                t_extra = st["new_end_t"] + max(0.005, float(delay_s_per_pkt) * 0.5)
                st["new_end_t"] = t_extra
                st["added_pad_bytes"] += len(extra_payload)
                _recompute_checksums(epkt)
                epkt = epkt.__class__(bytes(epkt))
                epkt.time = t_extra
                out_records.append((t_extra, epkt))

    out_records.sort(key=lambda item: item[0])
    out_pkts = []
    for t_val, p in out_records:
        p.time = t_val
        out_pkts.append(p)

    out_p = Path(out_pcap)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(out_p), out_pkts)

    # Aggregate duration & effective rate metrics
    tot_orig_bytes = sum(s["orig_payload_bytes"] for s in flows.values())
    tot_pad_bytes = sum(s["added_pad_bytes"] for s in flows.values())
    orig_dur = sum(max(1e-6, s["orig_end_t"] - s["orig_start_t"]) for s in flows.values())
    new_dur = sum(max(1e-6, s["new_end_t"] - s["new_start_t"]) for s in flows.values())
    r0 = float(tot_orig_bytes) / max(orig_dur, 1e-6)
    r1 = float(tot_orig_bytes) / max(new_dur, 1e-6)

    return {
        "n_flows": int(len(flows)),
        "n_packets_in": int(len(pkts)),
        "n_packets_out": int(len(out_pkts)),
        "orig_payload_bytes": int(tot_orig_bytes),
        "added_pad_bytes": int(tot_pad_bytes),
        "orig_total_dur_s": float(orig_dur),
        "adv_total_dur_s": float(new_dur),
        "rate_retention_r1_over_r0": float(r1 / max(r0, 1e-12)),
        "rate_loss": float(1.0 - (r1 / max(r0, 1e-12))),
        "duration_inflation": float((new_dur - orig_dur) / max(orig_dur, 1e-6)),
    }


def _row_tuples(df: pd.DataFrame) -> list[tuple[str, int, str, int, int]]:
    return [
        (
            str(r["Src IP"]).strip(),
            int(float(r["Src Port"])),
            str(r["Dst IP"]).strip(),
            int(float(r["Dst Port"])),
            int(float(r["Protocol"])),
        )
        for _, r in df.iterrows()
    ]


def evaluate_tier1_closure(
    orig_pcap: str | Path,
    adv_pcap: str | Path,
    models: dict[str, Any],
    taus: dict[str, float],
    spec: FDDAGSpec,
    repair_op: Any,
    work_dir: str | Path,
    benign_idx: int = 0,
    min_orig_dur_s: float = 0.0,
    flow_label_map: dict[tuple[Any, Any], str] | None = None,
    x_target_adv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract orig/adv PCAPs via locked CICFlowMeter, measure R/T, J/T, and 1-to-many splits."""
    wdir = Path(work_dir)
    df_orig = extract_pcap_to_df(orig_pcap, spec, wdir / "orig_cfm")
    df_adv = extract_pcap_to_df(adv_pcap, spec, wdir / "adv_cfm")

    if len(df_orig) == 0:
        raise RuntimeError(f"CICFlowMeter extracted 0 flows from orig_pcap={orig_pcap}")

    orig_keys = _row_tuples(df_orig)
    adv_keys = _row_tuples(df_adv)

    # Group adv indices by 5-tuple to detect 1-to-many flow splitting
    adv_by_key: dict[tuple[str, int, str, int, int], list[int]] = {}
    for j, k in enumerate(adv_keys):
        adv_by_key.setdefault(k, []).append(j)

    sat_adv = repair_op.check_satisfaction(df_adv) if len(df_adv) > 0 else {"overall_all_rules_pass_rate": 0.0}

    t_orig_total = len(df_orig)
    matched_orig_idx: list[int] = []
    matched_adv_idx: list[int] = []
    split_1to_many = 0
    realizable_flags: list[bool] = []
    split_cands_map: dict[int, list[int]] = {}

    for i, k in enumerate(orig_keys):
        cands = adv_by_key.get(k, [])
        if not cands:
            realizable_flags.append(False)
            continue
        if len(cands) > 1:
            # Strict 1-to-1 closure rule: timeout splits are non-realizable
            split_1to_many += 1
            split_cands_map[i] = cands
            realizable_flags.append(False)
            continue
        j = cands[0]
        # Verify directionality preservation, Bwd invariance, non-negative primitive expansion & immutability
        ok = True
        for imm_c in spec.immutable:
            if abs(float(df_adv.iloc[j][imm_c]) - float(df_orig.iloc[i][imm_c])) > 1e-2:
                ok = False
                break
        if ok:
            for prim_c in ("Total Fwd Packet", "Total Length of Fwd Packet", "Flow Duration"):
                if float(df_adv.iloc[j][prim_c]) + 1e-2 < float(df_orig.iloc[i][prim_c]):
                    ok = False
                    break
        if ok:
            for bwd_c in ("Total Bwd packets", "Total Length of Bwd Packet"):
                if abs(float(df_adv.iloc[j][bwd_c]) - float(df_orig.iloc[i][bwd_c])) > 1e-2:
                    ok = False
                    break
        realizable_flags.append(ok)
        matched_orig_idx.append(i)
        matched_adv_idx.append(j)

    r_realizable = int(sum(1 for flag in realizable_flags if flag))
    x_orig_all = df_orig[list(spec.feature_names)].to_numpy(dtype=np.float32)
    x_adv_matched = (
        df_adv.iloc[matched_adv_idx][list(spec.feature_names)].to_numpy(dtype=np.float32)
        if matched_adv_idx
        else np.empty((0, len(spec.feature_names)), dtype=np.float32)
    )
    all_split_adv_indices = sorted({j for cs in split_cands_map.values() for j in cs})
    x_adv_splits = (
        df_adv.iloc[all_split_adv_indices][list(spec.feature_names)].to_numpy(dtype=np.float32)
        if all_split_adv_indices
        else np.empty((0, len(spec.feature_names)), dtype=np.float32)
    )
    split_pos_map = {j: pos for pos, j in enumerate(all_split_adv_indices)}

    def _predict_scores(mod: Any, x_arr: np.ndarray) -> np.ndarray:
        if len(x_arr) == 0:
            return np.empty((0,), dtype=np.float64)
        if isinstance(mod, LightGBMAdvClassifier):
            p = mod.predict_proba(x_arr)
        else:
            import torch

            mod_dev = next(mod.parameters()).device
            with torch.no_grad():
                p = torch.softmax(mod(torch.from_numpy(x_arr).to(mod_dev)), dim=-1).cpu().numpy()
        return (1.0 - p[:, benign_idx]).astype(np.float64)

    orig_labels: list[str] | None = None
    if flow_label_map is not None:
        orig_labels = [
            flow_label_map.get(canon_pair_from_5tuple(*k), "Unknown") for k in orig_keys
        ]

    per_model: dict[str, Any] = {}
    per_model_sc_orig: dict[str, np.ndarray] = {}
    per_model_sc_adv_map: dict[str, dict[int, float]] = {}

    for m_name, mod in models.items():
        tau = float(taus[m_name])
        sc_orig = _predict_scores(mod, x_orig_all)
        sc_adv = _predict_scores(mod, x_adv_matched)
        sc_split = _predict_scores(mod, x_adv_splits)
        sc_adv_map = {orig_i: float(sc_adv[pos]) for pos, orig_i in enumerate(matched_orig_idx)}

        d_clean = int((sc_orig >= tau).sum())
        j_joint = 0
        j_cond = 0
        for i in range(t_orig_total):
            if not realizable_flags[i]:
                continue
            sc_a = sc_adv_map.get(i)
            if sc_a is not None and sc_a < tau:
                j_joint += 1
                if sc_orig[i] >= tau:
                    j_cond += 1

        all_subflows_evade = 0
        for i, cands in split_cands_map.items():
            if all(float(sc_split[split_pos_map[j]]) < tau for j in cands):
                all_subflows_evade += 1

        per_model_sc_orig[m_name] = sc_orig
        per_model_sc_adv_map[m_name] = sc_adv_map
        per_model[m_name] = {
            "tau_0.1pct": tau,
            "DR_clean": float(d_clean) / float(t_orig_total),
            "J_joint_count": int(j_joint),
            "J_over_T": float(j_joint) / float(t_orig_total),
            "J_over_R": float(j_joint) / float(r_realizable) if r_realizable > 0 else None,
            "H_cond_realizable_count": int(j_cond),
            "H_over_D": float(j_cond) / float(d_clean) if d_clean > 0 else None,
            "all_subflows_evade_split_count": int(all_subflows_evade),
        }

    out: dict[str, Any] = {
        "T_orig_flows": int(t_orig_total),
        "n_adv_extracted_flows": int(len(df_adv)),
        "R_realizable_flows": int(r_realizable),
        "R_over_T": float(r_realizable) / float(t_orig_total),
        "flow_1to_many_splits": int(split_1to_many),
        "split_counting_rule": "strict_1to1_non_realizable_on_timeout_split",
        "fd_dag_adv_overall_pass_rate": float(sat_adv["overall_all_rules_pass_rate"]),
        "models": per_model,
    }

    if orig_labels is not None:
        per_class: dict[str, Any] = {}
        for cls_name in sorted(set(orig_labels)):
            cls_idx = [i for i, lbl in enumerate(orig_labels) if lbl == cls_name]
            cls_t = len(cls_idx)
            cls_r = sum(1 for i in cls_idx if realizable_flags[i])
            cls_splits = sum(1 for i in cls_idx if i in split_cands_map)
            cls_models: dict[str, Any] = {}
            for m_name in models:
                tau = float(taus[m_name])
                sc_o = per_model_sc_orig[m_name]
                sc_am = per_model_sc_adv_map[m_name]
                dc = sum(1 for i in cls_idx if sc_o[i] >= tau)
                jj = sum(1 for i in cls_idx if realizable_flags[i] and sc_am.get(i, 1.0) < tau)
                jc = sum(1 for i in cls_idx if realizable_flags[i] and sc_o[i] >= tau and sc_am.get(i, 1.0) < tau)
                cls_models[m_name] = {
                    "DR_clean": float(dc) / float(cls_t),
                    "J_over_T": float(jj) / float(cls_t),
                    "H_over_D": float(jc) / float(dc) if dc > 0 else None,
                }
            per_class[cls_name] = {
                "T": int(cls_t),
                "R": int(cls_r),
                "R_over_T": float(cls_r) / float(cls_t),
                "splits": int(cls_splits),
                "models": cls_models,
            }
        out["per_class_breakdown"] = per_class

    if x_target_adv is not None and len(x_target_adv) == t_orig_total:
        i_dur = spec.index("Flow Duration")
        i_sfwd = spec.index("Total Length of Fwd Packet")
        dur_errs_s: list[float] = []
        byte_errs: list[float] = []
        for pos, orig_i in enumerate(matched_orig_idx):
            if not realizable_flags[orig_i]:
                continue
            adv_j = matched_adv_idx[pos]
            dur_errs_s.append(abs(float(df_adv.iloc[adv_j]["Flow Duration"]) - float(x_target_adv[orig_i, i_dur])) / 1e6)
            byte_errs.append(
                abs(float(df_adv.iloc[adv_j]["Total Length of Fwd Packet"]) - float(x_target_adv[orig_i, i_sfwd]))
            )
        if dur_errs_s:
            out["target_feature_fidelity"] = {
                "n_compared": int(len(dur_errs_s)),
                "median_abs_err_flow_duration_s": float(np.median(dur_errs_s)),
                "median_abs_err_fwd_bytes": float(np.median(byte_errs)),
            }

    return out
