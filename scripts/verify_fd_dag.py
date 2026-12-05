"""CLI to inspect FD-DAG coverage and check satisfaction on clean Parquet or synthetic data."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.synthetic import generate_synthetic_cic_csv


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify FD-DAG coverage and satisfaction.")
    parser.add_argument(
        "--fd-dag",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "fd_dag_cic.yaml"),
        help="Path to FD-DAG YAML config.",
    )
    parser.add_argument("--parquet", type=str, default=None, help="Path to processed Parquet file.")
    parser.add_argument("--synthetic", action="store_true", help="Generate and verify synthetic CIC data.")
    parser.add_argument("--max-rows", type=int, default=50_000, help="Max rows to check.")
    parser.add_argument("--min-pass-rate", type=float, default=0.99, help="Required minimum overall pass rate.")
    args = parser.parse_args()

    spec = load_fd_dag(args.fd_dag)
    coverage = spec.coverage_summary()
    print("=== FD-DAG Coverage Summary ===")
    print(json.dumps(coverage, indent=2))

    repair_op = build_repair_operator(spec, compile_cuda=False)

    if args.synthetic:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "synthetic_cic.csv"
            generate_synthetic_cic_csv(csv_path, n_benign=1000, n_attempted=50, seed=42, fd_dag_spec=spec)
            df = pd.read_csv(csv_path)
    elif args.parquet is not None:
        table = pq.read_table(args.parquet, columns=list(spec.feature_names))
        if table.num_rows > args.max_rows:
            table = table.slice(0, args.max_rows)
        df = table.to_pandas()
    else:
        print("Specify either --parquet <path> or --synthetic.", file=sys.stderr)
        return 2

    satisfaction = repair_op.check_satisfaction(df)
    print("\n=== Clean Data Satisfaction Rates ===")
    for rule, rate in sorted(satisfaction.items()):
        print(f"  {rule:36s}: {rate:.6f}")

    overall = satisfaction["overall_all_rules_pass_rate"]
    if overall < args.min_pass_rate:
        print(
            f"\nERROR: overall_all_rules_pass_rate={overall:.6f} < min_pass_rate={args.min_pass_rate:.6f}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
