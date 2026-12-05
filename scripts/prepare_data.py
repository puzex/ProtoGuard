"""Convert raw CIC-IDS2017 CSVs to float32 Parquet and build anti-leakage splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constraints.fd_dag import load_fd_dag
from src.data.preprocess import convert_cic_csv_to_parquet, create_anti_leakage_splits


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Parquet and anti-leakage splits.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "cic2017.yaml"),
        help="Dataset YAML config path.",
    )
    parser.add_argument("--chunksize", type=int, default=100_000, help="CSV read chunk size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    ds_cfg = cfg["dataset"]
    sp_cfg = cfg["splits"]

    raw_dir = PROJECT_ROOT / ds_cfg["raw_csv_dir"]
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    spec = load_fd_dag(PROJECT_ROOT / ds_cfg["fd_dag_config"])
    parquet_path = PROJECT_ROOT / ds_cfg["parquet_path"]
    splits_dir = PROJECT_ROOT / ds_cfg["splits_dir"]

    print(f"Converting {len(csv_files)} CSV files from {raw_dir} -> {parquet_path} ...", flush=True)
    conv_summary = convert_cic_csv_to_parquet(
        csv_paths=csv_files,
        out_parquet=parquet_path,
        fd_dag_spec=spec,
        config=cfg,
        chunksize=args.chunksize,
    )

    ratios = tuple(float(x) for x in sp_cfg["ratios"])
    assert len(ratios) == 4
    split_meta = create_anti_leakage_splits(
        parquet_path=parquet_path,
        out_dir=splits_dir,
        benign_label_id=0,
        ratios=ratios,  # type: ignore[arg-type]
        min_benign_cal=int(sp_cfg.get("min_benign_cal", 3000)),
        min_benign_test=int(sp_cfg.get("min_benign_test", 3000)),
        max_stratified_per_class=int(sp_cfg.get("max_stratified_per_class", 500)),
        minority_max_train_ratio=float(sp_cfg.get("minority_max_train_ratio", 0.01)),
        seed=args.seed,
    )

    combined = {
        "conversion": conv_summary,
        "splits": split_meta,
    }
    print(json.dumps(combined, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
