"""Packet-level synthetic CICFlowMeter CSV generator matching BasicFlow.java."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.constraints.fd_dag import FDDAGSpec, load_fd_dag


def _sample_stats(values: list[float]) -> tuple[float, float, float, float]:
    """Match Apache Commons Math SummaryStatistics (n-1 sample std)."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mn = float(arr.min())
    mx = float(arr.max())
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n >= 2 else 0.0
    return mn, mx, mu, sd


def _simulate_single_flow(
    rng: np.random.Generator,
    label_name: str,
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    proto: int,
    ts_us: int,
    n_fwd: int,
    n_bwd: int,
    fwd_payloads: list[int],
    bwd_payloads: list[int],
    fwd_hdr_per_pkt: int,
    bwd_hdr_per_pkt: int,
    fwd_iats_us: list[float],
    bwd_iats_us: list[float],
) -> dict[str, Any]:
    """Build exact BasicFlow.dumpFlowBasedFeaturesEx() row from packet lists."""
    # Interleave Fwd and Bwd timestamps starting at t=0 (exact integer microseconds)
    fwd_iats_int = [int(round(dt)) for dt in fwd_iats_us]
    bwd_iats_int = [int(round(dt)) for dt in bwd_iats_us]
    fwd_times = [0]
    for dt in fwd_iats_int:
        fwd_times.append(fwd_times[-1] + dt)

    if n_bwd > 0:
        bwd_start = int(round(min(fwd_times[-1] * 0.25 + float(rng.uniform(50.0, 500.0)), fwd_times[-1] + 500.0)))
        bwd_times = [bwd_start]
        for dt in bwd_iats_int:
            bwd_times.append(bwd_times[-1] + dt)
    else:
        bwd_times = []

    all_times = sorted(fwd_times + bwd_times)
    flow_dur = int(all_times[-1] - all_times[0]) if len(all_times) >= 2 else 0
    flow_iats = [float(all_times[i + 1] - all_times[i]) for i in range(len(all_times) - 1)]

    s_fwd = float(sum(fwd_payloads))
    s_bwd = float(sum(bwd_payloads))
    s_tot = s_fwd + s_bwd
    n_tot = n_fwd + n_bwd

    f_min, f_max, f_mean, f_std = _sample_stats([float(v) for v in fwd_payloads])
    b_min, b_max, b_mean, b_std = _sample_stats([float(v) for v in bwd_payloads])
    p_min, p_max, p_mean, p_std = _sample_stats([float(v) for v in (fwd_payloads + bwd_payloads)])
    p_var = p_std * p_std

    _, _, fiat_mean, fiat_std = _sample_stats(flow_iats)
    fiat_min = min(flow_iats) if flow_iats else 0.0
    fiat_max = max(flow_iats) if flow_iats else 0.0

    fwdiat_tot = float(sum(fwd_iats_int)) if n_fwd > 1 else 0.0
    fwdiat_min, fwdiat_max, fwdiat_mean, fwdiat_std = _sample_stats(
        [float(v) for v in fwd_iats_int] if n_fwd > 1 else []
    )

    bwdiat_tot = float(sum(bwd_iats_int)) if n_bwd > 1 else 0.0
    bwdiat_min, bwdiat_max, bwdiat_mean, bwdiat_std = _sample_stats(
        [float(v) for v in bwd_iats_int] if n_bwd > 1 else []
    )

    if flow_dur > 0:
        dur_sec = float(flow_dur) / 1.0e6
        flow_bytes_s = s_tot / dur_sec
        flow_pkts_s = float(n_tot) / dur_sec
        fwd_pkts_s = float(n_fwd) / dur_sec
        bwd_pkts_s = float(n_bwd) / dur_sec
    else:
        flow_bytes_s = -1.0
        flow_pkts_s = -1.0
        fwd_pkts_s = 0.0
        bwd_pkts_s = 0.0

    f_hdr_len = n_fwd * fwd_hdr_per_pkt
    b_hdr_len = n_bwd * bwd_hdr_per_pkt

    f_psh = int(rng.integers(0, max(1, n_fwd // 2 + 1))) if proto == 6 else 0
    b_psh = int(rng.integers(0, max(1, n_bwd // 2 + 1))) if (proto == 6 and n_bwd > 0) else 0
    f_urg = 0
    b_urg = 0
    f_rst = 1 if (proto == 6 and label_name == "PortScan") else 0
    b_rst = 1 if (proto == 6 and label_name == "PortScan" and n_bwd > 0) else 0

    fin_cnt = 1 if (proto == 6 and label_name == "BENIGN" and n_fwd >= 3) else 0
    syn_cnt = 1 if proto == 6 else 0
    ack_cnt = max(0, n_tot - 1) if proto == 6 else 0
    f_retrans = 1 if (proto == 6 and rng.random() < 0.05) else 0
    b_retrans = 0

    sf_count = 1 if flow_dur <= 1_000_000 else max(1, int(flow_dur // 1_000_000))
    act_mean = float(flow_dur) * 0.6 if flow_dur > 1_000_000 else 0.0
    act_min = act_mean * 0.8
    act_max = act_mean * 1.2
    idl_mean = float(flow_dur) * 0.4 if flow_dur > 1_000_000 else 0.0
    idl_min = idl_mean * 0.8
    idl_max = idl_mean * 1.2

    ts_str = pd.Timestamp(ts_us, unit="us").strftime("%Y-%m-%d %H:%M:%S")
    flow_id = f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-{proto}"

    return {
        "Flow ID": flow_id,
        "Src IP": src_ip,
        "Src Port": src_port,
        "Dst IP": dst_ip,
        "Dst Port": dst_port,
        "Protocol": proto,
        "Timestamp": ts_str,
        "Flow Duration": flow_dur,
        "Total Fwd Packet": n_fwd,
        "Total Bwd packets": n_bwd,
        "Total Length of Fwd Packet": int(s_fwd),
        "Total Length of Bwd Packet": int(s_bwd),
        "Fwd Packet Length Max": f_max,
        "Fwd Packet Length Min": f_min,
        "Fwd Packet Length Mean": f_mean,
        "Fwd Packet Length Std": f_std,
        "Bwd Packet Length Max": b_max,
        "Bwd Packet Length Min": b_min,
        "Bwd Packet Length Mean": b_mean,
        "Bwd Packet Length Std": b_std,
        "Flow Bytes/s": flow_bytes_s,
        "Flow Packets/s": flow_pkts_s,
        "Flow IAT Mean": fiat_mean,
        "Flow IAT Std": fiat_std,
        "Flow IAT Max": fiat_max,
        "Flow IAT Min": fiat_min,
        "Fwd IAT Total": fwdiat_tot,
        "Fwd IAT Mean": fwdiat_mean,
        "Fwd IAT Std": fwdiat_std,
        "Fwd IAT Max": fwdiat_max,
        "Fwd IAT Min": fwdiat_min,
        "Bwd IAT Total": bwdiat_tot,
        "Bwd IAT Mean": bwdiat_mean,
        "Bwd IAT Std": bwdiat_std,
        "Bwd IAT Max": bwdiat_max,
        "Bwd IAT Min": bwdiat_min,
        "Fwd PSH Flags": f_psh,
        "Bwd PSH Flags": b_psh,
        "Fwd URG Flags": f_urg,
        "Bwd URG Flags": b_urg,
        "Fwd RST Flags": f_rst,
        "Bwd RST Flags": b_rst,
        "Fwd Header Length": f_hdr_len,
        "Bwd Header Length": b_hdr_len,
        "Fwd Packets/s": fwd_pkts_s,
        "Bwd Packets/s": bwd_pkts_s,
        "Packet Length Min": p_min,
        "Packet Length Max": p_max,
        "Packet Length Mean": p_mean,
        "Packet Length Std": p_std,
        "Packet Length Variance": p_var,
        "FIN Flag Count": fin_cnt,
        "SYN Flag Count": syn_cnt,
        "RST Flag Count": f_rst + b_rst,
        "PSH Flag Count": f_psh + b_psh,
        "ACK Flag Count": ack_cnt,
        "URG Flag Count": f_urg + b_urg,
        "CWR Flag Count": 0,
        "ECE Flag Count": 0,
        "Down/Up Ratio": float(n_bwd) / float(n_fwd) if n_fwd > 0 else 0.0,
        "Average Packet Size": p_mean,
        "Fwd Segment Size Avg": f_mean,
        "Bwd Segment Size Avg": b_mean,
        "Fwd Bytes/Bulk Avg": 0.0,
        "Fwd Packet/Bulk Avg": 0.0,
        "Fwd Bulk Rate Avg": 0.0,
        "Bwd Bytes/Bulk Avg": 0.0,
        "Bwd Packet/Bulk Avg": 0.0,
        "Bwd Bulk Rate Avg": 0.0,
        "Subflow Fwd Packets": float(n_fwd) / float(sf_count),
        "Subflow Fwd Bytes": s_fwd / float(sf_count),
        "Subflow Bwd Packets": float(n_bwd) / float(sf_count),
        "Subflow Bwd Bytes": s_bwd / float(sf_count),
        "FWD Init Win Bytes": 65535 if proto == 6 else 0,
        "Bwd Init Win Bytes": 29200 if (proto == 6 and n_bwd > 0) else 0,
        "Fwd Act Data Pkts": sum(1 for v in fwd_payloads if v >= 1),
        "Fwd Seg Size Min": fwd_hdr_per_pkt if n_fwd > 0 else 0,
        "Active Mean": act_mean,
        "Active Std": 0.0,
        "Active Max": act_max,
        "Active Min": act_min,
        "Idle Mean": idl_mean,
        "Idle Std": 0.0,
        "Idle Max": idl_max,
        "Idle Min": idl_min,
        "ICMP Code": 0 if proto == 1 else -1,
        "ICMP Type": 8 if proto == 1 else -1,
        "Total TCP Flow Time": flow_dur if proto == 6 else 0,
        "Label": label_name,
        "Attempted Category": -1,
    }


def generate_synthetic_cic_csv(
    csv_path: str | Path,
    n_benign: int = 8000,
    attack_counts: dict[str, int] | None = None,
    n_attempted: int = 200,
    seed: int = 42,
    fd_dag_spec: FDDAGSpec | None = None,
) -> Path:
    """Generate a physically valid synthetic CICFlowMeter CSV with session groups & edge cases."""
    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fd_dag_spec is None:
        fd_dag_spec = load_fd_dag(Path(__file__).resolve().parents[2] / "configs" / "fd_dag_cic.yaml")

    if attack_counts is None:
        attack_counts = {
            "DoS Hulk": 2200,
            "PortScan": 1200,
            "BruteForce": 600,
            "WebAttack": 120,
        }

    rng = np.random.default_rng(seed)
    base_ts_us = 1_500_000_000_000_000

    rows: list[dict[str, Any]] = []
    class_plan: list[tuple[str, int]] = [("BENIGN", n_benign)] + list(attack_counts.items())
    if n_attempted > 0:
        class_plan.append(("DoS Hulk - Attempted", n_attempted))

    session_counter = 0
    for label_name, count in class_plan:
        # Allocate ~4 flows per session group so group-stratified splitting has rich groups.
        i = 0
        while i < count:
            grp_size = min(count - i, int(rng.integers(2, 7)))
            session_counter += 1
            src_ip = f"192.168.{(session_counter // 250) % 250 + 1}.{session_counter % 250 + 1}"
            dst_ip = f"10.0.{(session_counter // 50) % 50 + 1}.{session_counter % 40 + 1}"
            grp_ts_us = base_ts_us + (session_counter % 400) * 600_000_000

            for k in range(grp_size):
                ts_us = grp_ts_us + k * int(rng.integers(1000, 50_000))
                src_port = int(rng.integers(1024, 65000))

                if label_name in ("BENIGN", "DoS Hulk - Attempted"):
                    proto = 17 if rng.random() < 0.25 else 6
                    dst_port = 53 if proto == 17 else int(rng.choice([80, 443, 22]))
                    if k == 0 and i == 0 and label_name == "BENIGN":
                        # Force single-packet zero-duration edge case
                        n_fwd, n_bwd = 1, 0
                    elif k == 1 and i < 10 and label_name == "BENIGN":
                        # Force two-packet flow edge case
                        n_fwd, n_bwd = 2, 0
                    else:
                        n_fwd = int(rng.integers(3, 12))
                        n_bwd = int(rng.integers(1, 10))
                    f_hdr = 20 if proto == 6 else 8
                    b_hdr = 20 if proto == 6 else 8
                    f_pl = rng.integers(40, 900, size=n_fwd).tolist()
                    b_pl = rng.integers(60, 1200, size=n_bwd).tolist()
                    f_iat = rng.uniform(500.0, 25000.0, size=max(0, n_fwd - 1)).tolist()
                    b_iat = rng.uniform(500.0, 25000.0, size=max(0, n_bwd - 1)).tolist()
                elif label_name == "DoS Hulk":
                    proto = 6
                    dst_port = 80
                    n_fwd = int(rng.integers(5, 16))
                    n_bwd = int(rng.integers(1, 4))
                    f_hdr = 32
                    b_hdr = 20
                    f_pl = rng.integers(200, 650, size=n_fwd).tolist()
                    b_pl = rng.integers(40, 300, size=n_bwd).tolist()
                    f_iat = rng.uniform(50.0, 800.0, size=max(0, n_fwd - 1)).tolist()
                    b_iat = rng.uniform(100.0, 1500.0, size=max(0, n_bwd - 1)).tolist()
                elif label_name == "PortScan":
                    proto = 6
                    dst_port = int(rng.integers(20, 1024))
                    n_fwd = int(rng.integers(1, 4))
                    n_bwd = int(rng.integers(0, 2))
                    f_hdr = 24
                    b_hdr = 20
                    f_pl = rng.integers(0, 40, size=n_fwd).tolist()
                    b_pl = rng.integers(0, 20, size=n_bwd).tolist()
                    f_iat = rng.uniform(10.0, 400.0, size=max(0, n_fwd - 1)).tolist()
                    b_iat = rng.uniform(10.0, 400.0, size=max(0, n_bwd - 1)).tolist()
                elif label_name == "BruteForce":
                    proto = 6
                    dst_port = 22
                    n_fwd = int(rng.integers(6, 14))
                    n_bwd = int(rng.integers(4, 10))
                    f_hdr = 32
                    b_hdr = 32
                    f_pl = rng.integers(80, 260, size=n_fwd).tolist()
                    b_pl = rng.integers(80, 240, size=n_bwd).tolist()
                    f_iat = rng.uniform(2000.0, 18000.0, size=max(0, n_fwd - 1)).tolist()
                    b_iat = rng.uniform(2000.0, 18000.0, size=max(0, n_bwd - 1)).tolist()
                else:  # WebAttack (minority)
                    proto = 6
                    dst_port = 80
                    n_fwd = int(rng.integers(4, 10))
                    n_bwd = int(rng.integers(2, 6))
                    f_hdr = 32
                    b_hdr = 20
                    f_pl = rng.integers(750, 1380, size=n_fwd).tolist()
                    b_pl = rng.integers(150, 600, size=n_bwd).tolist()
                    f_iat = rng.uniform(1500.0, 12000.0, size=max(0, n_fwd - 1)).tolist()
                    b_iat = rng.uniform(1500.0, 12000.0, size=max(0, n_bwd - 1)).tolist()

                rows.append(
                    _simulate_single_flow(
                        rng=rng,
                        label_name=label_name,
                        src_ip=src_ip,
                        dst_ip=dst_ip,
                        src_port=src_port,
                        dst_port=dst_port,
                        proto=proto,
                        ts_us=ts_us,
                        n_fwd=n_fwd,
                        n_bwd=n_bwd,
                        fwd_payloads=f_pl,
                        bwd_payloads=b_pl,
                        fwd_hdr_per_pkt=f_hdr,
                        bwd_hdr_per_pkt=b_hdr,
                        fwd_iats_us=f_iat,
                        bwd_iats_us=b_iat,
                    )
                )
            i += grp_size

    df = pd.DataFrame(rows)
    # Shuffle rows while preserving group IDs derived from IP pair + timestamp window
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    return out_path
