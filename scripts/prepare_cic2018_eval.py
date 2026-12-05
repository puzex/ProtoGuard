"""Streaming low-RAM builder for CSE-CIC-IDS2018 cross-year evaluation Parquet and splits."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constraints.fd_dag import load_fd_dag
from src.data.preprocess import _compute_session_group_ids

COARSE_NAMES = [
    "Benign",
    "Botnet",
    "DDoS",
    "DoS",
    "BruteForce",
    "Infiltration_Portscan",
    "WebAttack",
    "Heartbleed_2017Only",
]

LABEL_2018_TO_COARSE: dict[str, int] = {
    "BENIGN": 0,
    "Botnet Ares": 1,
    "DDoS-HOIC": 2,
    "DDoS-LOIC-HTTP": 2,
    "DDoS-LOIC-UDP": 2,
    "DoS GoldenEye": 3,
    "DoS Hulk": 3,
    "DoS Slowloris": 3,
    "SSH-BruteForce": 4,
    "Infiltration - Communication Victim Attacker": 5,
    "Infiltration - Dropbox Download": 5,
    "Infiltration - NMAP Portscan": 5,
    "Web Attack - Brute Force": 6,
    "Web Attack - SQL": 6,
    "Web Attack - XSS": 6,
}

# Explicit alignment with CIC-IDS2017 label_map (data/splits/cic2017/split_metadata.json)
LABEL_2017_TO_COARSE_NAME: dict[str, int] = {
    "BENIGN": 0,
    "Botnet": 1,
    "DDoS": 2,
    "DoS GoldenEye": 3,
    "DoS Hulk": 3,
    "DoS Slowhttptest": 3,
    "DoS Slowloris": 3,
    "FTP-Patator": 4,
    "SSH-Patator": 4,
    "Heartbleed": 7,
    "Infiltration": 5,
    "Infiltration - Portscan": 5,
    "Portscan": 5,
    "Web Attack - Brute Force": 6,
    "Web Attack - SQL Injection": 6,
    "Web Attack - XSS": 6,
}


class _Reservoir:
    """Fixed-capacity streaming reservoir sampling rows as compact float32 + metadata."""

    def __init__(self, cap: int, rng: np.random.Generator) -> None:
        self.cap = int(cap)
        self.rng = rng
        self.seen = 0
        self.x: list[np.ndarray] = []
        self.meta: list[tuple[str, str, str]] = []

    def add_batch(self, x_arr: np.ndarray, m_arr: np.ndarray) -> None:
        n = x_arr.shape[0]
        if n == 0:
            return
        if self.seen + n <= self.cap:
            for i in range(n):
                self.x.append(x_arr[i].copy())
                self.meta.append((str(m_arr[i, 0]), str(m_arr[i, 1]), str(m_arr[i, 2])))
            self.seen += n
            return

        for i in range(n):
            self.seen += 1
            if len(self.x) < self.cap:
                self.x.append(x_arr[i].copy())
                self.meta.append((str(m_arr[i, 0]), str(m_arr[i, 1]), str(m_arr[i, 2])))
            else:
                j = int(self.rng.integers(0, self.seen))
                if j < self.cap:
                    self.x[j] = x_arr[i].copy()
                    self.meta[j] = (str(m_arr[i, 0]), str(m_arr[i, 1]), str(m_arr[i, 2]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare low-RAM CSE-CIC-IDS2018 cross-year eval Parquet/splits.")
    parser.add_argument("--fd-dag", default=str(PROJECT_ROOT / "configs" / "fd_dag_cic.yaml"))
    parser.add_argument("--csv-dir", default=str(PROJECT_ROOT / "data" / "raw_csv" / "cic2018_improved"))
    parser.add_argument("--cic2017-meta", default=str(PROJECT_ROOT / "data" / "splits" / "cic2017" / "split_metadata.json"))
    parser.add_argument("--out-parquet", default=str(PROJECT_ROOT / "data" / "processed_parquet" / "cic2018_eval.parquet"))
    parser.add_argument("--out-splits-dir", default=str(PROJECT_ROOT / "data" / "splits" / "cic2018_eval"))
    parser.add_argument("--benign-per-file", type=int, default=20_000)
    parser.add_argument("--mal-cap-per-class", type=int, default=20_000)
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--window-seconds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()

    spec = load_fd_dag(args.fd_dag)
    feature_cols = list(spec.feature_names)
    meta_cols = ["Src IP", "Dst IP", "Timestamp", "Label"]
    needed_cols = set(feature_cols) | set(meta_cols)

    csv_paths = sorted(Path(args.csv_dir).glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {args.csv_dir}")

    with Path(args.cic2017_meta).open("r", encoding="utf-8") as handle:
        meta_2017 = json.load(handle)
    fine_to_coarse_2017 = {
        str(int(fid)): int(LABEL_2017_TO_COARSE_NAME[name])
        for name, fid in meta_2017["label_map"].items()
    }

    rng = np.random.default_rng(args.seed)
    attempted_counts: Counter[str] = Counter()
    raw_valid_counts: Counter[str] = Counter()
    total_rows_read = 0
    total_rows_dropped_nonfinite = 0
    mal_reservoirs: dict[str, _Reservoir] = {}
    benign_x_list: list[np.ndarray] = []
    benign_m_list: list[tuple[str, str, str]] = []

    for f_idx, csv_p in enumerate(csv_paths):
        benign_res = _Reservoir(
            cap=args.benign_per_file,
            rng=np.random.default_rng(args.seed + 100 + f_idx),
        )
        print(f"[CIC2018 {f_idx + 1}/{len(csv_paths)}] Streaming {csv_p.name} ...", flush=True)
        for chunk in pd.read_csv(
            csv_p,
            chunksize=args.chunksize,
            usecols=lambda c: str(c).strip() in needed_cols,
            low_memory=False,
        ):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            total_rows_read += len(chunk)

            labels_raw = chunk["Label"].astype(str).str.strip()
            att_mask = labels_raw.str.endswith("- Attempted")
            if att_mask.any():
                for orig_lbl, cnt in labels_raw[att_mask].value_counts().items():
                    attempted_counts[str(orig_lbl)] += int(cnt)
            cleaned_labels = labels_raw.where(~att_mask, "BENIGN").to_numpy()

            feat_df = chunk[feature_cols].apply(pd.to_numeric, errors="coerce")
            x_np = feat_df.to_numpy(dtype=np.float32, copy=True)
            finite_mask = np.isfinite(x_np).all(axis=1)
            if not finite_mask.all():
                total_rows_dropped_nonfinite += int((~finite_mask).sum())
                x_np = x_np[finite_mask]
                cleaned_labels = cleaned_labels[finite_mask]
                meta_sub = chunk.loc[finite_mask, ["Src IP", "Dst IP", "Timestamp"]].to_numpy(dtype=object)
            else:
                meta_sub = chunk[["Src IP", "Dst IP", "Timestamp"]].to_numpy(dtype=object)

            if x_np.shape[0] == 0:
                continue

            unique_lbls = np.unique(cleaned_labels)
            for lbl in unique_lbls:
                lbl_str = str(lbl)
                if lbl_str not in LABEL_2018_TO_COARSE:
                    raise KeyError(f"Unexpected cleaned CIC-2018 label: {lbl_str!r}")
                mask = cleaned_labels == lbl_str
                n_lbl = int(mask.sum())
                raw_valid_counts[lbl_str] += n_lbl
                if lbl_str == "BENIGN":
                    benign_res.add_batch(x_np[mask], meta_sub[mask])
                else:
                    if lbl_str not in mal_reservoirs:
                        mal_reservoirs[lbl_str] = _Reservoir(
                            cap=args.mal_cap_per_class,
                            rng=np.random.default_rng(args.seed + 1000 + len(mal_reservoirs)),
                        )
                    mal_reservoirs[lbl_str].add_batch(x_np[mask], meta_sub[mask])

        if benign_res.x:
            benign_x_list.append(np.stack(benign_res.x, axis=0))
            benign_m_list.extend(benign_res.meta)
        print(
            f"  kept benign={len(benign_res.x)} (seen={benign_res.seen:,}), "
            f"mal_classes={len(mal_reservoirs)}, total_read={total_rows_read:,}",
            flush=True,
        )

    other_2018_labels = sorted(lbl for lbl in mal_reservoirs.keys())
    fine_label_map_2018: dict[str, int] = {"BENIGN": 0}
    for i, lbl in enumerate(other_2018_labels, start=1):
        fine_label_map_2018[lbl] = i

    x_blocks: list[np.ndarray] = benign_x_list
    m_rows: list[tuple[str, str, str]] = benign_m_list
    n_benign_total = sum(arr.shape[0] for arr in benign_x_list)
    fine_blocks: list[np.ndarray] = [np.zeros(n_benign_total, dtype=np.int32)]
    coarse_blocks: list[np.ndarray] = [np.zeros(n_benign_total, dtype=np.int32)]

    for lbl in other_2018_labels:
        res = mal_reservoirs[lbl]
        fid = fine_label_map_2018[lbl]
        cid = LABEL_2018_TO_COARSE[lbl]
        bx = np.stack(res.x, axis=0)
        x_blocks.append(bx)
        m_rows.extend(res.meta)
        fine_blocks.append(np.full(bx.shape[0], fid, dtype=np.int32))
        coarse_blocks.append(np.full(bx.shape[0], cid, dtype=np.int32))

    x_all = np.concatenate(x_blocks, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(m_rows, columns=["Src IP", "Dst IP", "Timestamp"])
    g_all = _compute_session_group_ids(meta_df, window_seconds=args.window_seconds).astype(np.int32)
    y_fine_all = np.concatenate(fine_blocks, axis=0).astype(np.int32)
    y_coarse_all = np.concatenate(coarse_blocks, axis=0).astype(np.int32)

    out_pq = Path(args.out_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(x_all, columns=feature_cols)
    df_out["fine_label_id"] = y_fine_all
    df_out["coarse_label_id"] = y_coarse_all
    df_out["group_id"] = g_all
    table = pa.Table.from_pandas(df_out, preserve_index=False)
    pq.write_table(table, out_pq, compression="snappy")

    # Anti-leakage group split of BENIGN into disjoint 2018 Calibration vs Test benign
    benign_idx_all = np.where(y_fine_all == 0)[0]
    benign_groups = g_all[benign_idx_all]
    # 2-fold StratifiedGroupKFold (or balanced random group split) for ~50% cal / ~50% test benign
    uniq_b_groups = np.unique(benign_groups)
    perm_groups = uniq_b_groups[rng.permutation(len(uniq_b_groups))]
    mid = len(perm_groups) // 2
    cal_group_set = set(perm_groups[:mid].tolist())
    is_cal = np.isin(benign_groups, list(cal_group_set))
    cal_benign_idx = np.sort(benign_idx_all[is_cal]).astype(np.int64)
    test_benign_idx = np.sort(benign_idx_all[~is_cal]).astype(np.int64)

    overlap_groups = set(g_all[cal_benign_idx].tolist()) & set(g_all[test_benign_idx].tolist())
    assert len(overlap_groups) == 0, f"Group leakage between 2018 cal and test benign: {len(overlap_groups)}"
    assert len(cal_benign_idx) >= 3000 and len(test_benign_idx) >= 3000

    mal_idx_all = np.where(y_fine_all != 0)[0]
    test_idx = np.sort(np.concatenate([test_benign_idx, mal_idx_all])).astype(np.int64)

    # Locked stratified malicious subset for C-PGD (<=300 per fine class) & CAA (<=25 per fine class)
    strat_parts: list[np.ndarray] = []
    caa_parts: list[np.ndarray] = []
    for lbl in other_2018_labels:
        fid = fine_label_map_2018[lbl]
        pos = np.where(y_fine_all == fid)[0]
        if pos.shape[0] > 300:
            s_chosen = rng.choice(pos, size=300, replace=False)
        else:
            s_chosen = pos
        strat_parts.append(s_chosen)
        if s_chosen.shape[0] > 25:
            c_chosen = rng.choice(s_chosen, size=25, replace=False)
        else:
            c_chosen = s_chosen
        caa_parts.append(c_chosen)

    stratified_mal_idx = np.sort(np.concatenate(strat_parts)).astype(np.int64)
    caa_sub_idx = np.sort(np.concatenate(caa_parts)).astype(np.int64)

    splits_dir = Path(args.out_splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        splits_dir / "splits.npz",
        cal_benign_idx=cal_benign_idx,
        test_benign_idx=test_benign_idx,
        test_idx=test_idx,
        mal_idx=mal_idx_all.astype(np.int64),
        stratified_mal_idx=stratified_mal_idx,
        caa_sub_idx=caa_sub_idx,
    )

    fine_pop_counts = {
        str(fine_label_map_2018[lbl]): int(cnt) for lbl, cnt in sorted(raw_valid_counts.items())
    }
    coarse_pop_counts: Counter[int] = Counter()
    for lbl, cnt in raw_valid_counts.items():
        coarse_pop_counts[LABEL_2018_TO_COARSE[lbl]] += int(cnt)

    sample_counts_fine = {
        lbl: int((y_fine_all == fine_label_map_2018[lbl]).sum())
        for lbl in sorted(fine_label_map_2018.keys())
    }

    split_meta: dict[str, Any] = {
        "parquet_path": str(out_pq),
        "total_rows_read_raw": int(total_rows_read),
        "total_rows_dropped_nonfinite": int(total_rows_dropped_nonfinite),
        "total_rows_retained_eval": int(x_all.shape[0]),
        "attempted_merged_to_benign_counts": dict(sorted(attempted_counts.items())),
        "raw_valid_counts": dict(sorted(raw_valid_counts.items())),
        "coarse_names": COARSE_NAMES,
        "fine_label_map_2018": fine_label_map_2018,
        "fine_to_coarse_2018": {str(fine_label_map_2018[k]): v for k, v in LABEL_2018_TO_COARSE.items()},
        "fine_to_coarse_2017": fine_to_coarse_2017,
        "fine_pop_counts_raw": fine_pop_counts,
        "coarse_pop_counts_raw": {str(k): int(v) for k, v in sorted(coarse_pop_counts.items())},
        "eval_sample_counts_fine": sample_counts_fine,
        "n_benign_cal": int(cal_benign_idx.shape[0]),
        "n_benign_test": int(test_benign_idx.shape[0]),
        "n_benign_cal_groups": int(len(cal_group_set)),
        "n_benign_test_groups": int(len(uniq_b_groups) - len(cal_group_set)),
        "n_test_total": int(test_idx.shape[0]),
        "n_mal_total": int(mal_idx_all.shape[0]),
        "n_stratified_mal_cpgd": int(stratified_mal_idx.shape[0]),
        "n_caa_sub": int(caa_sub_idx.shape[0]),
    }
    with (splits_dir / "split_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(split_meta, handle, indent=2)

    print(
        f"Saved {out_pq} ({x_all.shape[0]:,} rows) & splits in {splits_dir}\n"
        f"  cal_benign={len(cal_benign_idx):,}, test_benign={len(test_benign_idx):,}, "
        f"mal={len(mal_idx_all):,}, strat_mal={len(stratified_mal_idx):,}, caa_sub={len(caa_sub_idx):,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
