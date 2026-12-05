"""Locked GintsEngelen/CICFlowMeter CLI wrapper emitting exact 83-column FD-DAG DataFrames."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.constraints.fd_dag import FDDAGSpec

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFM_BIN = (
    PROJECT_ROOT
    / "third_party"
    / "CICFlowMeter"
    / "build"
    / "distributions"
    / "CICFlowMeter-4.0"
    / "bin"
    / "cfm"
)
DEFAULT_JAVA_HOME = Path("/home/user/miniconda3/envs/cfm_jdk8")

# Engelen FlowFeature.java names "Total Connection Flow Time" while cic2017_improved CSVs use "Total TCP Flow Time"
CFM_COL_ALIASES: dict[str, str] = {
    "Total Connection Flow Time": "Total TCP Flow Time",
}
META_COLS = ("Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp")


def extract_pcap_to_df(
    pcap_path: str | Path,
    spec: FDDAGSpec,
    work_dir: str | Path,
    *,
    cfm_bin: str | Path = DEFAULT_CFM_BIN,
    java_home: str | Path = DEFAULT_JAVA_HOME,
    java_opts: str = "-Xmx4g",
) -> pd.DataFrame:
    """Run locked CICFlowMeter CLI on pcap_path and return DataFrame aligned to spec.feature_names."""
    src_pcap = Path(pcap_path).resolve()
    if not src_pcap.exists():
        raise FileNotFoundError(f"PCAP file not found: {src_pcap}")
    if src_pcap.name.endswith(".downloading"):
        raise ValueError(f"Refusing to open incomplete .downloading PCAP: {src_pcap}")

    cfm_exec = Path(cfm_bin).resolve()
    if not cfm_exec.exists():
        raise FileNotFoundError(f"CICFlowMeter executable not found: {cfm_exec}")

    wdir = Path(work_dir).resolve()
    in_dir = wdir / "input"
    out_dir = wdir / "output"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale files in work_dir input/output and symlink/copy single target PCAP
    for p in in_dir.iterdir():
        p.unlink()
    for p in out_dir.iterdir():
        p.unlink()

    link_pcap = in_dir / src_pcap.name
    try:
        link_pcap.symlink_to(src_pcap)
    except OSError:
        import shutil

        shutil.copy2(src_pcap, link_pcap)

    env = os.environ.copy()
    env["JAVA_HOME"] = str(java_home)
    env["JAVA_OPTS"] = str(java_opts)
    env["PATH"] = f"{Path(java_home) / 'bin'}:{env.get('PATH', '')}"

    proc = subprocess.run(
        [str(cfm_exec), str(in_dir), str(out_dir)],
        cwd=str(cfm_exec.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CICFlowMeter failed (rc={proc.returncode}) on {src_pcap}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    csv_files = sorted(out_dir.glob("*_Flow.csv"))
    if not csv_files:
        csv_files = sorted(out_dir.glob("*.csv"))
    if not csv_files:
        raise RuntimeError(
            f"CICFlowMeter produced no CSV in {out_dir}.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    frames = [pd.read_csv(cp, low_memory=False) for cp in csv_files]
    df = pd.concat(frames, axis=0, ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    for src_col, dst_col in CFM_COL_ALIASES.items():
        if src_col in df.columns and dst_col not in df.columns:
            df[dst_col] = df[src_col]

    missing_feats = [c for c in spec.feature_names if c not in df.columns]
    if missing_feats:
        raise KeyError(f"CICFlowMeter CSV missing FD-DAG features: {missing_feats}")

    for feat in spec.feature_names:
        df[feat] = pd.to_numeric(df[feat], errors="coerce").astype(np.float32)

    feat_mat = df[list(spec.feature_names)].to_numpy(dtype=np.float32)
    finite_mask = np.isfinite(feat_mat).all(axis=1)
    if not finite_mask.all():
        df = df.iloc[finite_mask].reset_index(drop=True)

    keep_cols = [c for c in META_COLS if c in df.columns] + [
        c for c in spec.feature_names if c not in META_COLS
    ]
    return df[keep_cols].copy()
