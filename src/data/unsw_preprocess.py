"""UNSW-NB15 preprocessor: official train/test CSV -> float32 Parquet & block-grouped splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.constraints.fd_dag import FDDAGSpec


def prepare_unsw_parquet_and_splits(
    train_csv: str | Path,
    test_csv: str | Path,
    out_parquet: str | Path,
    splits_dir: str | Path,
    fd_dag_spec: FDDAGSpec,
    config: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Convert official UNSW-NB15 CSVs into float32 Parquet and block-grouped Train/Val/Cal/Test splits."""
    ds_cfg = config["dataset"]
    sp_cfg = config.get("splits", {})
    label_col = str(ds_cfg.get("label_column", "attack_cat"))
    benign_label = str(ds_cfg.get("benign_label", "Normal"))
    block_size = max(1, int(ds_cfg.get("block_size", 50)))

    df_tr = pd.read_csv(train_csv, encoding="utf-8-sig")
    df_te = pd.read_csv(test_csv, encoding="utf-8-sig")
    df_tr.columns = [str(c).strip() for c in df_tr.columns]
    df_te.columns = [str(c).strip() for c in df_te.columns]

    # Fit categorical vocabularies strictly on training split (0 reserved for unseen test values)
    vocab_maps: dict[str, dict[str, int]] = {}
    for cat_col in ("proto", "service", "state"):
        tr_vals = df_tr[cat_col].astype(str).str.strip()
        te_vals = df_te[cat_col].astype(str).str.strip()
        uniq = sorted(tr_vals.unique().tolist())
        mapping = {v: i for i, v in enumerate(uniq, start=1)}
        vocab_maps[cat_col] = mapping
        df_tr[f"{cat_col}_id"] = tr_vals.map(mapping).fillna(0).astype(np.float32)
        df_te[f"{cat_col}_id"] = te_vals.map(mapping).fillna(0).astype(np.float32)

    tr_lbl_str = df_tr[label_col].astype(str).str.strip()
    te_lbl_str = df_te[label_col].astype(str).str.strip()
    all_other = sorted({lbl for lbl in set(tr_lbl_str.unique()) | set(te_lbl_str.unique()) if lbl != benign_label})
    label_map: dict[str, int] = {benign_label: 0}
    for idx, lbl in enumerate(all_other, start=1):
        label_map[lbl] = idx

    df_tr["label_id"] = tr_lbl_str.map(label_map).to_numpy(dtype=np.int32)
    df_te["label_id"] = te_lbl_str.map(label_map).to_numpy(dtype=np.int32)

    df_tr["session_group_id"] = (df_tr["id"].to_numpy(dtype=np.int64) // block_size).astype(np.int32)
    df_te["session_group_id"] = (
        df_te["id"].to_numpy(dtype=np.int64) // block_size + 1_000_000
    ).astype(np.int32)

    feature_cols = list(fd_dag_spec.feature_names)
    combined = pd.concat(
        [
            df_tr[feature_cols + ["label_id", "session_group_id"]],
            df_te[feature_cols + ["label_id", "session_group_id"]],
        ],
        ignore_index=True,
    )
    for col in feature_cols:
        combined[col] = pd.to_numeric(combined[col], errors="raise").astype(np.float32)
    combined["label_id"] = combined["label_id"].astype(np.int32)
    combined["session_group_id"] = combined["session_group_id"].astype(np.int32)

    feat_np = combined[feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(feat_np).all():
        raise ValueError("Non-finite values encountered in UNSW-NB15 numeric features")

    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_dict = {col: combined[col].to_numpy(dtype=np.float32) for col in feature_cols}
    out_dict["label_id"] = combined["label_id"].to_numpy(dtype=np.int32)
    out_dict["session_group_id"] = combined["session_group_id"].to_numpy(dtype=np.int32)
    pq.write_table(pa.table(out_dict), out_p, compression="snappy")

    parquet_meta = {
        "parquet_path": str(out_p),
        "n_train_csv": int(len(df_tr)),
        "n_test_csv": int(len(df_te)),
        "total_rows_written": int(len(combined)),
        "label_map": label_map,
        "vocab_sizes": {k: len(v) for k, v in vocab_maps.items()},
        "feature_names": feature_cols,
    }
    with out_p.with_suffix(".meta.json").open("w", encoding="utf-8") as handle:
        json.dump(parquet_meta, handle, indent=2)

    # Split official training portion by block group + rarest-attack-first into train/val/cal
    n_tr_rows = int(len(df_tr))
    tr_labels = combined["label_id"].to_numpy(dtype=np.int64)[:n_tr_rows]
    tr_groups = combined["session_group_id"].to_numpy(dtype=np.int64)[:n_tr_rows]
    benign_id = 0
    ratios = tuple(float(r) for r in sp_cfg.get("train_val_cal_ratios", (0.70, 0.15, 0.15)))
    min_benign_cal = int(sp_cfg.get("min_benign_cal", 3000))
    min_benign_test = int(sp_cfg.get("min_benign_test", 3000))
    max_strat_per_cls = int(sp_cfg.get("max_stratified_per_class", 500))
    minority_ratio = float(sp_cfg.get("minority_max_train_ratio", 0.01))

    uniq_cls, cls_cnts = np.unique(tr_labels, return_counts=True)
    global_cnts = {int(c): int(cnt) for c, cnt in zip(uniq_cls, cls_cnts)}

    order = np.argsort(tr_groups, kind="mergesort")
    sorted_g = tr_groups[order]
    sorted_y = tr_labels[order]
    uniq_g, g_starts, g_cnts = np.unique(sorted_g, return_index=True, return_counts=True)

    cls_to_groups: dict[int, list[tuple[int, np.ndarray]]] = {int(c): [] for c in uniq_cls}
    for g_id, start, cnt in zip(uniq_g, g_starts, g_cnts):
        r_idx = order[start : start + cnt]
        g_y = sorted_y[start : start + cnt]
        mal_y = g_y[g_y != benign_id]
        prim = int(min(np.unique(mal_y), key=lambda c: global_cnts[int(c)])) if mal_y.size > 0 else benign_id
        cls_to_groups[prim].append((int(g_id), r_idx))

    rng = np.random.default_rng(seed)
    tr_split_names = ("train", "val", "cal")
    split_indices: dict[str, list[np.ndarray]] = {s: [] for s in tr_split_names}
    split_groups: dict[str, set[int]] = {s: set() for s in tr_split_names}

    ordered_cls = sorted(
        [c for c in global_cnts if c != benign_id], key=lambda c: global_cnts[c]
    ) + [benign_id]

    for cls_id in ordered_cls:
        grp_list = cls_to_groups.get(cls_id, [])
        if not grp_list:
            continue
        perm = rng.permutation(len(grp_list))
        shuffled = [grp_list[i] for i in perm]
        tot_rows_cls = sum(len(arr) for _, arr in shuffled)
        targets = {s: r * tot_rows_cls for s, r in zip(tr_split_names, ratios)}
        if cls_id == benign_id:
            targets["cal"] = max(targets["cal"], float(min_benign_cal))
            rem = max(0.0, float(tot_rows_cls) - targets["cal"])
            tv = ratios[0] + ratios[1]
            targets["train"] = rem * (ratios[0] / tv)
            targets["val"] = rem * (ratios[1] / tv)

        cur = {s: 0 for s in tr_split_names}
        if cls_id != benign_id and len(shuffled) >= 2:
            seed_pair = sorted(shuffled[:2], key=lambda item: -len(item[1]))
            rest = shuffled[2:]
            for s_name, (g_id, idx_arr) in zip(("train", "val"), seed_pair):
                split_indices[s_name].append(idx_arr)
                split_groups[s_name].add(g_id)
                cur[s_name] += len(idx_arr)
            shuffled = rest

        for g_id, idx_arr in shuffled:
            if cls_id == benign_id and cur["cal"] < min_benign_cal:
                chosen = "cal"
            else:
                chosen = max(tr_split_names, key=lambda s: targets[s] - cur[s])
            split_indices[chosen].append(idx_arr)
            split_groups[chosen].add(g_id)
            cur[chosen] += len(idx_arr)

    final_idx = {
        s: np.sort(np.concatenate(split_indices[s])).astype(np.int64)
        for s in tr_split_names
    }
    test_idx = np.arange(n_tr_rows, len(combined), dtype=np.int64)
    final_idx["test"] = test_idx
    all_groups = combined["session_group_id"].to_numpy(dtype=np.int64)
    split_groups["test"] = set(all_groups[test_idx].tolist())

    all_names = ("train", "val", "cal", "test")
    for i in range(4):
        for j in range(i + 1, 4):
            s1, s2 = all_names[i], all_names[j]
            assert not (split_groups[s1] & split_groups[s2]), f"Group overlap {s1} vs {s2}"
            assert len(np.intersect1d(final_idx[s1], final_idx[s2])) == 0

    all_labels = combined["label_id"].to_numpy(dtype=np.int64)
    n_b_cal = int((all_labels[final_idx["cal"]] == benign_id).sum())
    n_b_test = int((all_labels[final_idx["test"]] == benign_id).sum())
    assert n_b_cal >= min_benign_cal, f"n_b_cal={n_b_cal} < {min_benign_cal}"
    assert n_b_test >= min_benign_test, f"n_b_test={n_b_test} < {min_benign_test}"

    # Shared stratified malicious test sample IDs
    test_labels = all_labels[test_idx]
    strat_parts: list[np.ndarray] = []
    strat_counts: dict[int, int] = {}
    class_weights_pop: dict[int, int] = {}
    num_classes = len(label_map)
    for cls_id in range(1, num_classes):
        cls_test = test_idx[test_labels == cls_id]
        n_c = int(cls_test.shape[0])
        class_weights_pop[cls_id] = n_c
        if n_c == 0:
            strat_counts[cls_id] = 0
            continue
        m_c = min(max_strat_per_cls, n_c)
        strat_parts.append(rng.choice(cls_test, size=m_c, replace=False))
        strat_counts[cls_id] = m_c

    strat_mal_idx = np.sort(np.concatenate(strat_parts)).astype(np.int64)
    train_labels = all_labels[final_idx["train"]]
    n_train = max(1, len(train_labels))
    class_counts_train = [int((train_labels == c).sum()) for c in range(num_classes)]
    minority_classes = [
        c
        for c in range(1, num_classes)
        if class_counts_train[c] > 0 and (float(class_counts_train[c]) / float(n_train)) <= minority_ratio
    ]

    sp_dir = Path(splits_dir)
    sp_dir.mkdir(parents=True, exist_ok=True)
    npz_path = sp_dir / "splits.npz"
    np.savez_compressed(
        npz_path,
        train_idx=final_idx["train"],
        val_idx=final_idx["val"],
        cal_idx=final_idx["cal"],
        test_idx=final_idx["test"],
        stratified_mal_test_idx=strat_mal_idx,
    )

    split_meta = {
        "parquet_path": str(out_p),
        "splits_npz": str(npz_path),
        "benign_label_id": benign_id,
        "label_map": label_map,
        "num_classes": num_classes,
        "split_sizes": {s: int(len(final_idx[s])) for s in all_names},
        "n_groups_per_split": {s: int(len(split_groups[s])) for s in all_names},
        "n_benign_cal": n_b_cal,
        "n_benign_test": n_b_test,
        "class_counts_train": class_counts_train,
        "class_weights_pop": {str(k): v for k, v in class_weights_pop.items()},
        "minority_classes": minority_classes,
        "stratified_mal_total": int(len(strat_mal_idx)),
        "stratified_counts": {str(k): v for k, v in strat_counts.items()},
    }
    with (sp_dir / "split_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(split_meta, handle, indent=2)
    return split_meta
