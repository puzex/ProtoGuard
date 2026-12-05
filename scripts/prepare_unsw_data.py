"""Prepare UNSW-NB15 float32 Parquet and anti-leakage block-grouped splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constraints.fd_dag import load_fd_dag
from src.data.unsw_preprocess import prepare_unsw_parquet_and_splits


def main() -> int:
    with (PROJECT_ROOT / "configs" / "unsw_nb15.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    meta = prepare_unsw_parquet_and_splits(
        train_csv=PROJECT_ROOT / cfg["dataset"]["train_csv"],
        test_csv=PROJECT_ROOT / cfg["dataset"]["test_csv"],
        out_parquet=PROJECT_ROOT / cfg["dataset"]["parquet_path"],
        splits_dir=PROJECT_ROOT / cfg["dataset"]["splits_dir"],
        fd_dag_spec=spec,
        config=cfg,
        seed=42,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
