"""Prepare CIC-IoT-2023 (32 window-invariant features) leak-free contiguous-block splits & FD-DAG audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator

CATEGORY_TARGETS = {
    "Benign": 220_000,
    "DDoS": 100_000,
    "DoS": 50_000,
    "Mirai": 40_000,
    "Recon": 25_000,
    "Spoofing": 20_000,
    "Web": 3_500,
    "BruteForce": 2_500,
}


def main() -> int:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "ciciot2023.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    src_path = Path(cfg["dataset"]["raw_source_parquet"])
    pf = pq.ParquetFile(src_path)

    # 1. Stream metadata columns for full window-size artifact audit & exact sampling indices
    t_meta = pq.read_table(src_path, columns=["category", "label", "source_file", "packet_count", "rate_was_infinite"])
    df_meta = t_meta.to_pandas()

    window_audit: dict[str, Any] = {}
    for cat, g in df_meta.groupby("category"):
        pc = g["packet_count"].to_numpy()
        window_audit[str(cat)] = {
            "total_rows": int(len(pc)),
            "pct_packet_count_eq_10": float(np.mean(pc == 10)),
            "pct_packet_count_eq_100": float(np.mean(pc == 100)),
            "pct_packet_count_lt_10": float(np.mean(pc < 10)),
            "median_packet_count": float(np.median(pc)),
        }
    audit_json_p = PROJECT_ROOT / "results" / "logs" / "ciciot2023_window_artifact_audit.json"
    audit_json_p.parent.mkdir(parents=True, exist_ok=True)
    audit_json_p.write_text(json.dumps(window_audit, indent=2), encoding="utf-8")
    print(f"Saved window artifact audit to {audit_json_p}", flush=True)

    # 2. Filter packet_count >= 10 and finite rates, sample preserving source_file order & category quotas
    valid_mask = (df_meta["packet_count"].to_numpy() >= 10) & (~df_meta["rate_was_infinite"].to_numpy(dtype=bool))
    df_meta = df_meta.loc[valid_mask].copy()
    df_meta["orig_row_idx"] = np.flatnonzero(valid_mask)

    rng = np.random.default_rng(2025)
    selected_parts: list[pd.DataFrame] = []
    pop_counts_raw: dict[str, int] = {}
    for cat, target_n in CATEGORY_TARGETS.items():
        g = df_meta[df_meta["category"] == cat]
        pop_counts_raw[cat] = int(len(g))
        if len(g) <= target_n:
            chosen = g
        else:
            # Uniformly spaced / stratified by source_file preserving temporal order
            sf_counts = g["source_file"].value_counts()
            chosen_indices: list[np.ndarray] = []
            for sf, cnt in sf_counts.items():
                sf_g = g[g["source_file"] == sf]
                take = max(1, int(round(target_n * (cnt / len(g)))))
                take = min(take, len(sf_g))
                idx_pos = np.sort(rng.choice(len(sf_g), size=take, replace=False))
                chosen_indices.append(sf_g.iloc[idx_pos]["orig_row_idx"].to_numpy())
            all_c = np.sort(np.concatenate(chosen_indices))
            if len(all_c) > target_n:
                all_c = np.sort(rng.choice(all_c, size=target_n, replace=False))
            chosen = g[g["orig_row_idx"].isin(all_c)]
        selected_parts.append(chosen)

    df_sel_meta = pd.concat(selected_parts, ignore_index=True).sort_values("orig_row_idx").reset_index(drop=True)
    target_row_set = set(df_sel_meta["orig_row_idx"].tolist())
    print(f"Selected {len(df_sel_meta):,} valid rows across {df_sel_meta['category'].nunique()} categories", flush=True)

    # 3. Stream-read only selected rows for the 32 window-invariant features
    cols_to_read = list(spec.feature_names) + ["category", "source_file"]
    chunks: list[pd.DataFrame] = []
    offset = 0
    for rg_idx in range(pf.metadata.num_row_groups):
        rg_len = pf.metadata.row_group(rg_idx).num_rows
        rg_end = offset + rg_len
        local_keep = [r - offset for r in range(offset, rg_end) if r in target_row_set]
        if local_keep:
            df_rg = pf.read_row_group(rg_idx, columns=cols_to_read).to_pandas()
            chunks.append(df_rg.iloc[local_keep].copy())
        offset = rg_end
    df_all = pd.concat(chunks, ignore_index=True)

    for col in spec.feature_names:
        df_all[col] = df_all[col].astype(np.float32)

    # 4. Contiguous-block session_group_id + chronological split within each source_file
    block_size = int(cfg["dataset"].get("block_size", 100))
    benign_lbl = str(cfg["dataset"]["benign_label"])
    other_cats = sorted(c for c in CATEGORY_TARGETS if c != benign_lbl)
    label_map = {benign_lbl: 0, **{c: i + 1 for i, c in enumerate(other_cats)}}
    df_all["label_id"] = df_all["category"].map(label_map).astype(np.int64)

    df_all["session_group_id"] = -1
    split_tag = np.empty(len(df_all), dtype=object)
    next_gid = 0
    for sf, idx_arr in df_all.groupby("source_file", sort=False).groups.items():
        pos = np.asarray(list(idx_arr), dtype=np.int64)
        n_sf = len(pos)
        n_blocks = max(4, (n_sf + block_size - 1) // block_size)
        block_ids = np.array_split(pos, min(n_blocks, n_sf))
        gids = []
        for blk in block_ids:
            df_all.iloc[blk, df_all.columns.get_loc("session_group_id")] = next_gid
            gids.append((next_gid, blk))
            next_gid += 1
        nb = len(gids)
        b_tr = max(1, int(round(0.60 * nb)))
        b_va = max(1, int(round(0.10 * nb)))
        b_ca = max(1, int(round(0.15 * nb)))
        for bi, (_, blk) in enumerate(gids):
            if bi < b_tr:
                tag = "train"
            elif bi < b_tr + b_va:
                tag = "val"
            elif bi < b_tr + b_va + b_ca:
                tag = "cal"
            else:
                tag = "test"
            split_tag[blk] = tag

    train_idx = np.flatnonzero(split_tag == "train").astype(np.int64)
    val_idx = np.flatnonzero(split_tag == "val").astype(np.int64)
    cal_idx = np.flatnonzero(split_tag == "cal").astype(np.int64)
    test_idx = np.flatnonzero(split_tag == "test").astype(np.int64)

    # Assert ZERO group overlap
    g_arr = df_all["session_group_id"].to_numpy()
    sets = [set(g_arr[x].tolist()) for x in (train_idx, val_idx, cal_idx, test_idx)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sets[i] & sets[j]) == 0, f"Group overlap between split {i} and {j}"

    # Stratified malicious test subset (up to 500 per attack class)
    y_all = df_all["label_id"].to_numpy()
    strat_parts: list[np.ndarray] = []
    for cid in sorted(label_map.values()):
        if cid == 0:
            continue
        c_test = test_idx[y_all[test_idx] == cid]
        take = min(500, len(c_test))
        strat_parts.append(np.sort(rng.choice(c_test, size=take, replace=False)))
    strat_mal_test_idx = np.sort(np.concatenate(strat_parts)).astype(np.int64)

    # Save processed parquet & splits
    pq_out = PROJECT_ROOT / cfg["dataset"]["parquet_path"]
    pq_out.parent.mkdir(parents=True, exist_ok=True)
    save_cols = list(spec.feature_names) + ["label_id", "session_group_id"]
    pq.write_table(pa.Table.from_pandas(df_all[save_cols], preserve_index=False), pq_out)

    splits_dir = PROJECT_ROOT / cfg["dataset"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        splits_dir / "splits.npz",
        train_idx=train_idx,
        val_idx=val_idx,
        cal_idx=cal_idx,
        test_idx=test_idx,
        stratified_mal_test_idx=strat_mal_test_idx,
    )

    train_counts = np.bincount(y_all[train_idx], minlength=len(label_map))
    minority_classes = [
        int(cid) for cid in range(len(label_map))
        if cid != 0 and (train_counts[cid] / float(len(train_idx))) <= float(cfg["splits"]["minority_max_train_ratio"])
    ]
    class_weights_pop = {str(label_map[cat]): int(pop_counts_raw[cat]) for cat in CATEGORY_TARGETS}

    split_meta = {
        "dataset": "ciciot2023",
        "num_classes": len(label_map),
        "benign_label_id": 0,
        "label_map": label_map,
        "id_to_label": {str(v): k for k, v in label_map.items()},
        "minority_classes": minority_classes,
        "class_weights_pop": class_weights_pop,
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "cal": int(len(cal_idx)),
            "test": int(len(test_idx)),
            "stratified_mal_test": int(len(strat_mal_test_idx)),
        },
        "n_benign_cal": int((y_all[cal_idx] == 0).sum()),
        "n_benign_test": int((y_all[test_idx] == 0).sum()),
        "zero_session_overlap": True,
    }
    (splits_dir / "split_metadata.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    # 5. FD-DAG pre-repair audit + repair(x, 0) idempotency check
    rep_op = build_repair_operator(spec, compile_cuda=False)
    sat = rep_op.check_satisfaction(df_all[list(spec.feature_names)])
    x_chk = torch.from_numpy(df_all[list(spec.feature_names)].iloc[:4096].to_numpy(dtype=np.float32))
    with torch.no_grad():
        x_rep0 = rep_op.repair(x_chk, torch.zeros_like(x_chk))
    max_drift = float((x_rep0 - x_chk).abs().max().item())

    audit_lines = [f"{k}: {v:.6f}" for k, v in sat.items()]
    audit_lines.append(f"repair_zero_delta_max_abs_diff_4096: {max_drift:.6e}")
    audit_txt_p = PROJECT_ROOT / "results" / "logs" / "fd_dag_ciciot2023_audit.txt"
    audit_txt_p.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    print(f"FD-DAG audit overall_all_rules_pass_rate={sat['overall_all_rules_pass_rate']:.6f}, repair(x,0) max_diff={max_drift:.3e}", flush=True)
    assert sat["overall_all_rules_pass_rate"] >= 0.9999
    assert max_drift < 1e-4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
