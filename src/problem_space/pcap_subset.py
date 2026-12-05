"""Streaming anti-leakage subset extractor for raw CIC-IDS2017 PCAPNG files."""

from __future__ import annotations

import json
import socket
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data.preprocess import _compute_session_group_ids

DAY_CONFIGS: list[tuple[str, str, str]] = [
    ("tuesday", "Tuesday-WorkingHours.pcap", "ip and tcp and host 172.16.0.1"),
    ("wednesday", "Wednesday-WorkingHours.pcap", "ip and tcp and host 172.16.0.1"),
    (
        "thursday",
        "Thursday-WorkingHours.pcap",
        "ip and tcp and (host 172.16.0.1 or host 192.168.10.8)",
    ),
    (
        "friday",
        "Friday-WorkingHours.pcap",
        "ip and tcp and (host 172.16.0.1 or host 205.174.165.73)",
    ),
]

PORTSCAN_LABELS = {"Portscan", "Infiltration - Portscan"}


def canonical_5tuple(
    src_ip: str, src_port: int, dst_ip: str, dst_port: int, proto: int
) -> tuple[tuple[str, int], tuple[str, int], int]:
    """Return canonical unordered 5-tuple ((ip_a, port_a), (ip_b, port_b), proto)."""
    ep1 = (str(src_ip).strip(), int(src_port))
    ep2 = (str(dst_ip).strip(), int(dst_port))
    if ep1 <= ep2:
        return (ep1, ep2, int(proto))
    return (ep2, ep1, int(proto))


def canon_to_str(canon: tuple[tuple[str, int], tuple[str, int], int]) -> str:
    """Serialize canonical unordered 5-tuple to string key."""
    (ip_a, p_a), (ip_b, p_b), proto = canon
    return f"{ip_a}:{p_a}|{ip_b}:{p_b}|{proto}"


def str_to_canon(s: str) -> tuple[tuple[str, int], tuple[str, int], int]:
    """Parse canonical unordered 5-tuple string key back to tuple."""
    left, right, proto_s = s.split("|")
    ip_a, pa_s = left.rsplit(":", 1)
    ip_b, pb_s = right.rsplit(":", 1)
    return ((ip_a, int(pa_s)), (ip_b, int(pb_s)), int(proto_s))


def _read_exact(stream: Any, n: int) -> bytes:
    """Read exactly n bytes from a binary stream, returning shorter only on EOF."""
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        b = stream.read(rem)
        if not b:
            break
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _parse_ipv4_tcp_5tuple(pkt_bytes: bytes) -> tuple[tuple[str, int], tuple[str, int], int] | None:
    """Parse Ethernet (+ optional VLAN) / IPv4 / TCP canonical 5-tuple from raw frame bytes."""
    if len(pkt_bytes) < 14:
        return None
    ethertype = struct.unpack_from("!H", pkt_bytes, 12)[0]
    off = 14
    while ethertype in (0x8100, 0x88A8):
        if len(pkt_bytes) < off + 4:
            return None
        ethertype = struct.unpack_from("!H", pkt_bytes, off + 2)[0]
        off += 4
    if ethertype != 0x0800:
        return None
    if len(pkt_bytes) < off + 20:
        return None
    ver_ihl = pkt_bytes[off]
    if (ver_ihl >> 4) != 4:
        return None
    ihl = (ver_ihl & 0x0F) * 4
    if ihl < 20 or len(pkt_bytes) < off + ihl + 4:
        return None
    proto = pkt_bytes[off + 9]
    if proto != 6:
        return None
    src_ip = socket.inet_ntoa(pkt_bytes[off + 12 : off + 16])
    dst_ip = socket.inet_ntoa(pkt_bytes[off + 16 : off + 20])
    sport, dport = struct.unpack_from("!HH", pkt_bytes, off + ihl)
    return canonical_5tuple(src_ip, sport, dst_ip, dport, 6)


def _select_day_test_targets(
    csv_path: Path,
    day_name: str,
    test_groups: set[int],
    max_per_class: int,
    rng: np.random.Generator,
    isolation_gap_s: float = 5.0,
) -> list[dict[str, Any]]:
    """Select temporally isolated, strictly-test-split malicious TCP flows from a day CSV."""
    usecols = [
        "Src IP",
        "Src Port",
        "Dst IP",
        "Dst Port",
        "Protocol",
        "Timestamp",
        "Flow Duration",
        "Total Fwd Packet",
        "Total Bwd packets",
        "Total Length of Fwd Packet",
        "Label",
    ]
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]

    src_ips = df["Src IP"].astype(str).str.strip().tolist()
    dst_ips = df["Dst IP"].astype(str).str.strip().tolist()
    s_ports = pd.to_numeric(df["Src Port"], errors="coerce").fillna(-1).astype(int).tolist()
    d_ports = pd.to_numeric(df["Dst Port"], errors="coerce").fillna(-1).astype(int).tolist()
    protos = pd.to_numeric(df["Protocol"], errors="coerce").fillna(-1).astype(int).tolist()

    ts_dt = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
    ts_ns = ts_dt.astype("int64").to_numpy()
    valid_ts = ~ts_dt.isna().to_numpy()
    ts_start_s = np.where(valid_ts, ts_ns.astype(np.float64) / 1e9, 0.0)
    dur_us = pd.to_numeric(df["Flow Duration"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    ts_end_s = ts_start_s + np.maximum(0.0, dur_us) / 1e6

    all_canons = [
        canonical_5tuple(si, sp, di, dp, pr)
        for si, sp, di, dp, pr in zip(src_ips, s_ports, dst_ips, d_ports, protos)
    ]

    # Mark rows temporally isolated from any OTHER row sharing the same canonical 5-tuple
    by_canon: dict[tuple[tuple[str, int], tuple[str, int], int], list[tuple[int, float, float]]] = {}
    for pos, (c, ok_t, s_t, e_t) in enumerate(zip(all_canons, valid_ts, ts_start_s, ts_end_s)):
        if ok_t:
            by_canon.setdefault(c, []).append((pos, float(s_t), float(e_t)))

    is_isolated = np.zeros(len(df), dtype=bool)
    for items in by_canon.values():
        if len(items) == 1:
            is_isolated[items[0][0]] = True
        else:
            items.sort(key=lambda x: x[1])
            for k, (pos, s_k, e_k) in enumerate(items):
                prev_ok = k == 0 or (s_k - items[k - 1][2]) >= isolation_gap_s
                next_ok = k == len(items) - 1 or (items[k + 1][1] - e_k) >= isolation_gap_s
                if prev_ok and next_ok:
                    is_isolated[pos] = True

    df["_canon"] = all_canons
    df["_ts_start_s"] = ts_start_s
    df["_ts_end_s"] = ts_end_s
    df["_is_isolated"] = is_isolated

    labels = df["Label"].astype(str).str.strip()
    pure_mal_mask = (labels != "BENIGN") & (~labels.str.endswith("- Attempted"))
    df_mal = df[pure_mal_mask & df["_is_isolated"] & valid_ts].copy()
    if len(df_mal) == 0:
        return []

    df_mal["session_group_id"] = _compute_session_group_ids(df_mal, window_seconds=60)
    df_test = df_mal[df_mal["session_group_id"].isin(test_groups)].copy()
    if len(df_test) == 0:
        return []

    # At most one flow per canonical 5-tuple across the day's sampled set
    df_test = df_test.drop_duplicates(subset=["_canon"], keep="first").copy()
    df_test["Protocol"] = pd.to_numeric(df_test["Protocol"], errors="coerce")
    df_test["Flow Duration"] = pd.to_numeric(df_test["Flow Duration"], errors="coerce")
    df_test["Total Fwd Packet"] = pd.to_numeric(df_test["Total Fwd Packet"], errors="coerce")
    df_test["Total Length of Fwd Packet"] = pd.to_numeric(
        df_test["Total Length of Fwd Packet"], errors="coerce"
    )

    selected: list[dict[str, Any]] = []
    for lbl in sorted(df_test["Label"].astype(str).str.strip().unique()):
        g = df_test[df_test["Label"].astype(str).str.strip() == lbl]
        max_dur = 90_000_000 if lbl == "Web Attack - XSS" else 60_000_000
        mask = (
            (g["Protocol"] == 6)
            & (g["Flow Duration"] > 0)
            & (g["Flow Duration"] <= max_dur)
            & (g["Total Fwd Packet"] <= 400)
        )
        if lbl not in PORTSCAN_LABELS:
            mask = mask & (g["Total Fwd Packet"] >= 2) & (g["Total Length of Fwd Packet"] > 0)
        cand = g[mask]
        if len(cand) == 0:
            cand = g[(g["Protocol"] == 6) & (g["Flow Duration"] > 0) & (g["Total Fwd Packet"] <= 600)]
        if len(cand) == 0:
            continue

        idx_arr = np.arange(len(cand))
        if len(cand) > max_per_class:
            chosen = np.sort(rng.choice(idx_arr, size=max_per_class, replace=False))
            cand = cand.iloc[chosen]

        for _, row in cand.iterrows():
            canon = row["_canon"]
            selected.append(
                {
                    "canon_key": canon_to_str(canon),
                    "label": str(lbl),
                    "day": day_name,
                    "src_ip": str(row["Src IP"]).strip(),
                    "src_port": int(row["Src Port"]),
                    "dst_ip": str(row["Dst IP"]).strip(),
                    "dst_port": int(row["Dst Port"]),
                    "ts_start_s": float(row["_ts_start_s"]),
                    "ts_end_s": float(row["_ts_end_s"]),
                    "csv_flow_duration": float(row["Flow Duration"]),
                    "csv_fwd_pkts": int(row["Total Fwd Packet"]),
                    "csv_fwd_bytes": float(row["Total Length of Fwd Packet"]),
                    "session_group_id": int(row["session_group_id"]),
                }
            )
    return selected


def _stream_day_pcap(
    pcap_file: Path,
    bpf: str,
    day_out_pcap: Path,
    target_windows: dict[tuple[tuple[str, int], tuple[str, int], int], tuple[float, float]],
) -> tuple[set[tuple[tuple[str, int], tuple[str, int], int]], int]:
    """Stream one PCAPNG via dd|tcpdump and write matching time-windowed 5-tuple packets."""
    dd = subprocess.Popen(
        ["dd", f"if={pcap_file}", "bs=4M", "status=none"],
        stdout=subprocess.PIPE,
    )
    td = subprocess.Popen(
        ["tcpdump", "-U", "-r", "-", "-w", "-", bpf],
        stdin=dd.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert dd.stdout is not None and td.stdout is not None
    dd.stdout.close()

    global_hdr = _read_exact(td.stdout, 24)
    if len(global_hdr) < 24:
        td.wait()
        dd.wait()
        raise RuntimeError(f"Failed to read libpcap header from tcpdump stream for {pcap_file}")

    magic_le = struct.unpack("<I", global_hdr[:4])[0]
    endian = ">" if magic_le in (0xD4C3B2A1, 0x4D3CB2A1) else "<"
    rec_struct = struct.Struct(f"{endian}IIII")

    day_matched: set[tuple[tuple[str, int], tuple[str, int], int]] = set()
    day_pkts_written = 0

    with day_out_pcap.open("wb") as day_fh:
        day_fh.write(global_hdr)
        while True:
            rec_hdr = _read_exact(td.stdout, 16)
            if len(rec_hdr) < 16:
                break
            ts_s, ts_us, incl_len, _orig_len = rec_struct.unpack(rec_hdr)
            pkt_bytes = _read_exact(td.stdout, incl_len)
            if len(pkt_bytes) < incl_len:
                break
            canon = _parse_ipv4_tcp_5tuple(pkt_bytes)
            if canon is None:
                continue
            win = target_windows.get(canon)
            if win is None:
                continue
            pkt_t = float(ts_s) + float(ts_us) * 1e-6
            if (win[0] - 0.5) <= pkt_t <= (win[1] + 1.5):
                day_fh.write(rec_hdr)
                day_fh.write(pkt_bytes)
                day_matched.add(canon)
                day_pkts_written += 1

    td_err = td.stderr.read().decode("utf-8", errors="replace") if td.stderr else ""
    td_rc = td.wait()
    dd_rc = dd.wait()
    if td_rc != 0:
        raise RuntimeError(f"tcpdump failed on {pcap_file} (rc={td_rc}, dd_rc={dd_rc}): {td_err}")

    return day_matched, day_pkts_written


def extract_cic2017_test_attack_pcaps(
    raw_pcap_dir: str | Path,
    raw_csv_dir: str | Path,
    parquet_path: str | Path,
    splits_npz_path: str | Path,
    out_dir: str | Path,
    max_per_class: int = 40,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Stream raw PCAPNG files with dd|tcpdump and extract unseen test-split attack flows."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    combined_pcap = out_path / "cic2017_tier1_test_mal_combined.pcap"
    manifest_path = out_path / "manifest.json"

    prev_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Reuse combined cache only if all 4 attack days (including wednesday) are already present
    if (
        not force
        and combined_pcap.exists()
        and combined_pcap.stat().st_size > 24
        and prev_manifest.get("counts_by_day", {}).get("wednesday", {}).get("matched_flows", 0) > 0
        and int(prev_manifest.get("n_matched_flows", 0)) > 0
    ):
        print(
            f"Reusing cached 4-day Tier-1 test PCAP subset: {combined_pcap} "
            f"({prev_manifest['n_matched_flows']} flows, {prev_manifest['n_packets_extracted']} pkts)",
            flush=True,
        )
        return prev_manifest

    splits = np.load(splits_npz_path)
    test_idx = splits["test_idx"]
    grp_col = pq.read_table(parquet_path, columns=["session_group_id"])["session_group_id"].to_numpy()
    test_groups = set(int(x) for x in np.unique(grp_col[test_idx]))

    rng = np.random.default_rng(seed)
    raw_pdir = Path(raw_pcap_dir)
    raw_cdir = Path(raw_csv_dir)

    prev_flows_by_day: dict[str, list[dict[str, Any]]] = {}
    for rec in prev_manifest.get("flows", []):
        prev_flows_by_day.setdefault(str(rec["day"]), []).append(rec)
    prev_counts = prev_manifest.get("counts_by_day", {})

    all_matched_records: list[dict[str, Any]] = []
    counts_by_day: dict[str, dict[str, int]] = {}
    raw_pcaps_used: list[str] = []
    day_pcaps_to_merge: list[Path] = []
    n_packets_total = 0
    n_target_total = 0

    for day_name, pcap_fname, bpf in DAY_CONFIGS:
        csv_p = raw_cdir / f"{day_name}.csv"
        pcap_file = raw_pdir / pcap_fname
        if not csv_p.exists() or not pcap_file.exists():
            continue

        day_out_pcap = out_path / f"{day_name}_test_mal.pcap"
        # Reuse already-extracted per-day PCAP if present in previous manifest and force=False
        if (
            not force
            and day_out_pcap.exists()
            and day_out_pcap.stat().st_size > 24
            and prev_counts.get(day_name, {}).get("matched_flows", 0) > 0
            and len(prev_flows_by_day.get(day_name, [])) > 0
        ):
            raw_pcaps_used.append(pcap_fname)
            day_pcaps_to_merge.append(day_out_pcap)
            day_cnt = prev_counts[day_name]
            counts_by_day[day_name] = dict(day_cnt)
            all_matched_records.extend(prev_flows_by_day[day_name])
            n_target_total += int(day_cnt["target_flows"])
            n_packets_total += int(day_cnt["packets_written"])
            print(
                f"[PCAP Cache] Reusing {day_name}: {day_cnt['matched_flows']} flows, "
                f"{day_cnt['packets_written']} packets",
                flush=True,
            )
            continue

        day_recs = _select_day_test_targets(
            csv_path=csv_p,
            day_name=day_name,
            test_groups=test_groups,
            max_per_class=max_per_class,
            rng=rng,
        )
        print(
            f"[PCAP Subset Select] {day_name}: {len(day_recs)} isolated test-split attack flows",
            flush=True,
        )
        if not day_recs:
            counts_by_day[day_name] = {"target_flows": 0, "matched_flows": 0, "packets_written": 0}
            continue

        target_windows = {
            str_to_canon(r["canon_key"]): (float(r["ts_start_s"]), float(r["ts_end_s"]))
            for r in day_recs
        }
        day_matched, day_pkts_written = _stream_day_pcap(
            pcap_file=pcap_file,
            bpf=bpf,
            day_out_pcap=day_out_pcap,
            target_windows=target_windows,
        )
        raw_pcaps_used.append(pcap_fname)
        day_pcaps_to_merge.append(day_out_pcap)
        matched_strs = {canon_to_str(c) for c in day_matched}
        day_matched_recs = [r for r in day_recs if r["canon_key"] in matched_strs]
        all_matched_records.extend(day_matched_recs)
        n_target_total += len(day_recs)
        n_packets_total += day_pkts_written
        counts_by_day[day_name] = {
            "target_flows": int(len(day_recs)),
            "matched_flows": int(len(day_matched_recs)),
            "packets_written": int(day_pkts_written),
        }
        print(
            f"[PCAP Stream] {day_name}: matched {len(day_matched_recs)}/{len(day_recs)} flows, "
            f"{day_pkts_written} packets",
            flush=True,
        )

    # Merge day_pcaps_to_merge into cic2017_tier1_test_mal_combined.pcap cleanly
    with combined_pcap.open("wb") as out_fh:
        wrote_hdr = False
        for dp in day_pcaps_to_merge:
            with dp.open("rb") as in_fh:
                gh = _read_exact(in_fh, 24)
                if len(gh) < 24:
                    continue
                if not wrote_hdr:
                    out_fh.write(gh)
                    wrote_hdr = True
                while True:
                    chunk = in_fh.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)

    counts_by_class: dict[str, int] = {}
    for r in all_matched_records:
        counts_by_class[r["label"]] = counts_by_class.get(r["label"], 0) + 1

    manifest = {
        "combined_pcap": str(combined_pcap),
        "raw_pcaps": raw_pcaps_used,
        "seed": int(seed),
        "max_per_class": int(max_per_class),
        "n_target_flows": int(n_target_total),
        "n_matched_flows": int(len(all_matched_records)),
        "n_packets_extracted": int(n_packets_total),
        "counts_by_day": counts_by_day,
        "counts_by_class": dict(sorted(counts_by_class.items())),
        "flows": all_matched_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
