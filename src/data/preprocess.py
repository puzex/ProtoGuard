"""Low-RAM chunked CSV -> float32 Parquet converter and anti-leakage splitter."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.constraints.fd_dag import FDDAGSpec


def _compute_session_group_ids(
    df: pd.DataFrame,
    window_seconds: int = 300,
) -> np.ndarray:
    """Hash canonical unordered (Src IP, Dst IP) + time bucket to int32 group IDs."""
    if "Src IP" in df.columns and "Dst IP" in df.columns:
        src = df["Src IP"].astype(str).str.strip().to_numpy()
        dst = df["Dst IP"].astype(str).str.strip().to_numpy()
    else:
        src = np.repeat("0.0.0.0", len(df))
        dst = np.repeat("0.0.0.0", len(df))

    if "Timestamp" in df.columns:
        ts = pd.to_datetime(df["Timestamp"], errors="coerce", utc=True)
        epoch_sec = (ts.astype("int64") // 1_000_000_000).fillna(0).to_numpy()
        buckets = (epoch_sec // max(1, int(window_seconds))).astype(np.int64)
    else:
        buckets = np.zeros(len(df), dtype=np.int64)

    out = np.empty(len(df), dtype=np.int32)
    for i in range(len(df)):
        a, b = src[i], dst[i]
        pair = f"{a}|{b}" if a <= b else f"{b}|{a}"
        key = f"{pair}|{buckets[i]}".encode("utf-8")
        out[i] = np.int32(zlib.crc32(key) & 0x7FFFFFFF)
    return out


def convert_cic_csv_to_parquet(
    csv_paths: str | Path | Sequence[str | Path],
    out_parquet: str | Path,
    fd_dag_spec: FDDAGSpec,
    config: dict[str, Any],
    chunksize: int = 100_000,
) -> dict[str, Any]:
    """Stream CIC CSV(s) into a float32/int32 Parquet file with Attempted label handling."""
    if isinstance(csv_paths, (str, Path)):
        paths = [Path(csv_paths)]
    else:
        paths = [Path(p) for p in csv_paths]

    ds_cfg = config["dataset"]
    label_col = str(ds_cfg.get("label_column", "Label"))
    benign_label = str(ds_cfg.get("benign_label", "BENIGN"))
    attempted_suffix = str(ds_cfg.get("attempted_suffix", "- Attempted"))
    window_sec = int(ds_cfg.get("session_window_seconds", 300))

    feature_cols = list(fd_dag_spec.feature_names)
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # First lightweight pass: collect raw label strings (excluding Attempted -> benign)
    raw_labels: set[str] = set()
    attempted_counts: dict[str, int] = {}
    total_rows_read = 0
    total_rows_dropped_nonfinite = 0

    for csv_p in paths:
        for chunk in pd.read_csv(csv_p, chunksize=chunksize, low_memory=False):
            chunk.columns = [str(c).strip() for c in chunk.columns]
            labels_str = chunk[label_col].astype(str).str.strip()
            att_mask = labels_str.str.endswith(attempted_suffix)
            if att_mask.any():
                for orig_lbl, cnt in labels_str[att_mask].value_counts().items():
                    attempted_counts[str(orig_lbl)] = attempted_counts.get(str(orig_lbl), 0) + int(cnt)
            cleaned = labels_str.where(~att_mask, benign_label)
            raw_labels.update(cleaned.unique().tolist())

    other_labels = sorted(lbl for lbl in raw_labels if lbl != benign_label)
    label_map: dict[str, int] = {benign_label: 0}
    for idx, lbl in enumerate(other_labels, start=1):
        label_map[lbl] = idx

    writer: pq.ParquetWriter | None = None
    total_rows_written = 0

    try:
        for csv_p in paths:
            for chunk in pd.read_csv(csv_p, chunksize=chunksize, low_memory=False):
                chunk.columns = [str(c).strip() for c in chunk.columns]
                total_rows_read += len(chunk)

                labels_str = chunk[label_col].astype(str).str.strip()
                att_mask = labels_str.str.endswith(attempted_suffix)
                labels_clean = labels_str.where(~att_mask, benign_label)

                feat_df = chunk[feature_cols].apply(pd.to_numeric, errors="coerce")
                feat_np = feat_df.to_numpy(dtype=np.float64)
                finite_mask = np.isfinite(feat_np).all(axis=1)
                n_bad = int((~finite_mask).sum())
                total_rows_dropped_nonfinite += n_bad

                if not finite_mask.any():
                    continue

                feat_clean = feat_np[finite_mask].astype(np.float32)
                grp_ids = _compute_session_group_ids(chunk.iloc[finite_mask], window_seconds=window_sec)
                lbl_ids = labels_clean.iloc[finite_mask].map(label_map).to_numpy(dtype=np.int32)

                out_dict: dict[str, np.ndarray] = {
                    col: feat_clean[:, j] for j, col in enumerate(feature_cols)
                }
                out_dict["label_id"] = lbl_ids
                out_dict["session_group_id"] = grp_ids
                table = pa.table(out_dict)

                if writer is None:
                    writer = pq.ParquetWriter(out_path, table.schema, compression="snappy")
                writer.write_table(table)
                total_rows_written += len(lbl_ids)
    finally:
        if writer is not None:
            writer.close()

    meta_path = out_path.with_suffix(".meta.json")
    summary = {
        "parquet_path": str(out_path),
        "total_rows_read": total_rows_read,
        "total_rows_dropped_nonfinite": total_rows_dropped_nonfinite,
        "total_rows_written": total_rows_written,
        "attempted_remapped_counts": attempted_counts,
        "attempted_remapped_total": int(sum(attempted_counts.values())),
        "label_map": label_map,
        "feature_names": feature_cols,
    }
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def create_anti_leakage_splits(
    parquet_path: str | Path,
    out_dir: str | Path,
    benign_label_id: int = 0,
    ratios: tuple[float, float, float, float] = (0.60, 0.10, 0.10, 0.20),
    min_benign_cal: int = 3000,
    min_benign_test: int = 3000,
    max_stratified_per_class: int = 500,
    minority_max_train_ratio: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Session-grouped + attack-stratified Train/Val/Cal/Test split with zero leakage checks."""
    p_path = Path(parquet_path)
    split_dir = Path(out_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    if not np.isclose(sum(ratios), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    tbl = pq.read_table(p_path, columns=["label_id", "session_group_id"])
    labels = tbl["label_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    groups = tbl["session_group_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    n_total = len(labels)

    meta_json_path = p_path.with_suffix(".meta.json")
    label_map: dict[str, int] = {}
    if meta_json_path.exists():
        with meta_json_path.open("r", encoding="utf-8") as handle:
            label_map = json.load(handle).get("label_map", {})

    # Count global class frequencies for assigning mixed-class groups to rarest attack class
    uniq_cls, cls_cnts = np.unique(labels, return_counts=True)
    global_counts = {int(c): int(cnt) for c, cnt in zip(uniq_cls, cls_cnts)}

    # Build group -> row indices mapping
    order = np.argsort(groups, kind="mergesort")
    sorted_groups = groups[order]
    sorted_labels = labels[order]
    uniq_groups, group_starts, group_counts = np.unique(
        sorted_groups, return_index=True, return_counts=True
    )

    class_to_groups: dict[int, list[tuple[int, np.ndarray]]] = {int(c): [] for c in uniq_cls}
    for g_id, start, cnt in zip(uniq_groups, group_starts, group_counts):
        row_idx = order[start : start + cnt]
        g_labels = sorted_labels[start : start + cnt]
        mal_in_grp = g_labels[g_labels != benign_label_id]
        if mal_in_grp.size > 0:
            primary_cls = int(min(np.unique(mal_in_grp), key=lambda c: global_counts[int(c)]))
        else:
            primary_cls = int(benign_label_id)
        class_to_groups[primary_cls].append((int(g_id), row_idx))

    rng = np.random.default_rng(seed)
    split_names = ("train", "val", "cal", "test")
    split_indices: dict[str, list[np.ndarray]] = {s: [] for s in split_names}
    split_groups: dict[str, set[int]] = {s: set() for s in split_names}

    # Assign attack classes first (rarest first), then benign
    ordered_classes = sorted(
        [c for c in global_counts if c != benign_label_id],
        key=lambda c: global_counts[c],
    ) + [benign_label_id]

    for cls_id in ordered_classes:
        grp_list = class_to_groups.get(cls_id, [])
        if not grp_list:
            continue
        perm = rng.permutation(len(grp_list))
        shuffled = [grp_list[i] for i in perm]

        total_rows_cls = sum(len(idx) for _, idx in shuffled)
        target_rows = {s: r * total_rows_cls for s, r in zip(split_names, ratios)}
        if cls_id == benign_label_id:
            target_rows["cal"] = max(target_rows["cal"], float(min_benign_cal))
            target_rows["test"] = max(target_rows["test"], float(min_benign_test))
            rem = max(0.0, float(total_rows_cls) - target_rows["cal"] - target_rows["test"])
            tv_sum = ratios[0] + ratios[1]
            target_rows["train"] = rem * (ratios[0] / tv_sum)
            target_rows["val"] = rem * (ratios[1] / tv_sum)

        cur_rows = {s: 0 for s in split_names}
        # Guarantee every attack class with >= 3 session groups populates train, test, and val
        if cls_id != benign_label_id and len(shuffled) >= 3:
            # Put largest of the first 3 groups into train for stable representation
            seed_three = sorted(shuffled[:3], key=lambda item: -len(item[1]))
            rest = shuffled[3:]
            for s_name, (g_id, idx_arr) in zip(("train", "test", "val"), seed_three):
                split_indices[s_name].append(idx_arr)
                split_groups[s_name].add(g_id)
                cur_rows[s_name] += len(idx_arr)
            shuffled = rest

        for g_id, idx_arr in shuffled:
            if cls_id == benign_label_id:
                # Prioritize satisfying cal and test benign minimums if deficit remains
                cal_def = min_benign_cal - cur_rows["cal"]
                test_def = min_benign_test - cur_rows["test"]
                if cal_def > 0 or test_def > 0:
                    chosen = "cal" if cal_def >= test_def else "test"
                else:
                    chosen = max(
                        split_names,
                        key=lambda s: target_rows[s] - cur_rows[s],
                    )
            else:
                chosen = max(
                    split_names,
                    key=lambda s: target_rows[s] - cur_rows[s],
                )
            split_indices[chosen].append(idx_arr)
            split_groups[chosen].add(g_id)
            cur_rows[chosen] += len(idx_arr)

    final_idx: dict[str, np.ndarray] = {}
    for s in split_names:
        if split_indices[s]:
            final_idx[s] = np.sort(np.concatenate(split_indices[s])).astype(np.int64)
        else:
            final_idx[s] = np.empty(0, dtype=np.int64)

    # Anti-leakage assertions
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap_g = split_groups[s1] & split_groups[s2]
            assert not overlap_g, f"Session group leakage between {s1} and {s2}: {len(overlap_g)}"
            assert len(np.intersect1d(final_idx[s1], final_idx[s2])) == 0

    total_split_len = sum(len(v) for v in final_idx.values())
    assert total_split_len == n_total, f"Split row mismatch {total_split_len} != {n_total}"

    n_b_cal = int((labels[final_idx["cal"]] == benign_label_id).sum())
    n_b_test = int((labels[final_idx["test"]] == benign_label_id).sum())
    assert n_b_cal >= min_benign_cal, f"N_b_cal={n_b_cal} < {min_benign_cal}"
    assert n_b_test >= min_benign_test, f"N_b_test={n_b_test} < {min_benign_test}"

    # Shared stratified malicious test sample IDs: m_c = min(max_stratified_per_class, N_c)
    test_idx = final_idx["test"]
    test_labels = labels[test_idx]
    strat_parts: list[np.ndarray] = []
    strat_counts: dict[int, int] = {}
    class_weights_pop: dict[int, int] = {}

    for cls_id in sorted(c for c in global_counts if c != benign_label_id):
        cls_test_idx = test_idx[test_labels == cls_id]
        n_c = int(cls_test_idx.shape[0])
        class_weights_pop[int(cls_id)] = n_c
        if n_c == 0:
            strat_counts[int(cls_id)] = 0
            continue
        m_c = min(int(max_stratified_per_class), n_c)
        chosen = rng.choice(cls_test_idx, size=m_c, replace=False)
        strat_parts.append(chosen)
        strat_counts[int(cls_id)] = m_c

    stratified_mal_test_idx = (
        np.sort(np.concatenate(strat_parts)).astype(np.int64)
        if strat_parts
        else np.empty(0, dtype=np.int64)
    )

    # Freeze minority classes from train split
    train_labels = labels[final_idx["train"]]
    n_train = max(1, len(train_labels))
    num_classes = max(global_counts.keys()) + 1
    class_counts_train = [int((train_labels == c).sum()) for c in range(num_classes)]
    minority_classes = [
        c
        for c in range(num_classes)
        if c != benign_label_id
        and class_counts_train[c] > 0
        and (float(class_counts_train[c]) / float(n_train)) <= minority_max_train_ratio
    ]

    npz_path = split_dir / "splits.npz"
    np.savez_compressed(
        npz_path,
        train_idx=final_idx["train"],
        val_idx=final_idx["val"],
        cal_idx=final_idx["cal"],
        test_idx=final_idx["test"],
        stratified_mal_test_idx=stratified_mal_test_idx,
    )

    meta = {
        "parquet_path": str(p_path),
        "splits_npz": str(npz_path),
        "benign_label_id": int(benign_label_id),
        "label_map": label_map,
        "num_classes": num_classes,
        "split_sizes": {s: int(len(final_idx[s])) for s in split_names},
        "n_groups_per_split": {s: int(len(split_groups[s])) for s in split_names},
        "n_benign_cal": n_b_cal,
        "n_benign_test": n_b_test,
        "class_counts_train": class_counts_train,
        "class_weights_pop": {str(k): v for k, v in class_weights_pop.items()},
        "minority_classes": minority_classes,
        "stratified_mal_total": int(len(stratified_mal_test_idx)),
        "stratified_counts": {str(k): v for k, v in strat_counts.items()},
    }
    meta_out_path = split_dir / "split_metadata.json"
    with meta_out_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return meta
