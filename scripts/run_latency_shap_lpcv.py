"""Task 3.3: CPU/GPU latency overhead, RQ7 SHAP attribution shift, and LPCV benign rejection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import ALL_METHODS, _build_neural_architecture
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import exact_binomial_ci
from src.eval.latency import (
    benchmark_cpu_batch_throughput,
    benchmark_cpu_single_flow,
    benchmark_gpu_batch_throughput,
    count_model_size,
)
from src.problem_space.cfm_wrapper import extract_pcap_to_df
from src.models.backbones import FTTransformer, MLP
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime

SLUG_MAP = {
    "Undefended": "undefended",
    "DAE": "dae",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "CFA": "cfa",
    "Feature-Masking": "feature_masking",
    "LightGBM-Adv": "lightgbm_adv",
    "ProtoGuard": "protoguard",
}


class _MaliciousProbWrapper(nn.Module):
    """Scalar malicious score S_mal(x) = 1 - p(b | x) wrapper for SHAP GradientExplainer."""

    def __init__(self, inner: nn.Module, benign_idx: int) -> None:
        super().__init__()
        self.inner = inner
        self.benign_idx = int(benign_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.inner(x), dim=-1)
        return (1.0 - probs[:, self.benign_idx]).unsqueeze(-1)


def _node_group_map(spec: FDDAGSpec) -> dict[str, str]:
    gmap: dict[str, str] = {}
    for name in spec.immutable:
        gmap[name] = "immutable"
    for name in spec.env:
        gmap[name] = "env"
    for name in spec.monotonic_nonneg_primitives:
        gmap[name] = "action_monotonic"
    for name in spec.bounded_shape_vars:
        gmap[name] = "action_shape"
    for name in spec.deterministic_dep:
        gmap[name] = "deterministic_dep"
    return gmap


def _select_stratified_mal(strat_x: torch.Tensor, strat_y: np.ndarray, total_n: int = 500, seed: int = 2025) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    classes = sorted(int(c) for c in np.unique(strat_y))
    per_cls = max(1, total_n // max(1, len(classes)))
    chosen: list[np.ndarray] = []
    leftovers: list[np.ndarray] = []
    for c_id in classes:
        pos = np.where(strat_y == c_id)[0]
        rng.shuffle(pos)
        take = min(per_cls, len(pos))
        chosen.append(pos[:take])
        if len(pos) > take:
            leftovers.append(pos[take:])
    idx = np.concatenate(chosen)
    if idx.shape[0] < total_n and leftovers:
        pool = np.concatenate(leftovers)
        rng.shuffle(pool)
        idx = np.concatenate([idx, pool[: total_n - idx.shape[0]]])
    return strat_x[np.sort(idx[:total_n])]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run latency, SHAP attribution, and LPCV audit.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-cpu-iters", type=int, default=2000)
    parser.add_argument("--n-gpu-iters", type=int, default=500)
    parser.add_argument("--shap-mal-n", type=int, default=500)
    parser.add_argument("--shap-bg-n", type=int, default=200)
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--skip-lpcv", action="store_true")
    args = parser.parse_args()

    with (PROJECT_ROOT / "configs" / "cic2017.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    rt_cfg = cfg.get("runtime", {})
    device = configure_runtime(max_threads=1)
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    splits_dir = PROJECT_ROOT / cfg["dataset"]["splits_dir"]
    with (splits_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
        split_meta = json.load(handle)
    splits = np.load(splits_dir / "splits.npz")
    parquet_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["train_idx"])
    test_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])

    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "main_cic2017"

    # =========================================================================
    # Part A: CPU Single-Flow & GPU Batch=256 Latency Overhead
    # =========================================================================
    x1_np = test_ds.x[0].numpy()
    xb_256 = test_ds.x[:256]

    latency_models: list[tuple[str, Any, Path | None]] = []
    for m_name in ALL_METHODS:
        slug = SLUG_MAP[m_name]
        if m_name == "LightGBM-Adv":
            mod = LightGBMAdvClassifier.load(ckpt_dir / f"{slug}_seed{args.seed}.joblib")
        else:
            mod = _build_neural_architecture(m_name, norm, spec, num_classes, train_cfg)
            mod.load_state_dict(torch.load(ckpt_dir / f"{slug}_seed{args.seed}.pt", map_location="cpu", weights_only=True))
        latency_models.append((m_name, mod, log_dir / f"{slug}_seed{args.seed}.json"))

    mlp_pg = MLP(norm=norm, in_dim=len(spec.feature_names), num_classes=num_classes, hidden_dims=(256, 256, 128), dropout=0.15)
    mlp_pg.load_state_dict(
        torch.load(PROJECT_ROOT / "results" / "checkpoints" / "mlp_cic2017" / f"protoguard_seed{args.seed}.pt", map_location="cpu", weights_only=True)
    )
    latency_models.append(
        ("MLP_ProtoGuard", mlp_pg, PROJECT_ROOT / "results" / "logs" / "mlp_cic2017" / f"protoguard_seed{args.seed}.json")
    )

    ft_mod = FTTransformer(norm=norm, in_dim=len(spec.feature_names), num_classes=num_classes, d_token=64, n_heads=4, n_layers=3, dropout=0.1)
    ft_mod.load_state_dict(
        torch.load(PROJECT_ROOT / "results" / "checkpoints" / "ft_surrogate_cic2017" / f"ft_seed{args.seed}.pt", map_location="cpu", weights_only=True)
    )
    latency_models.append(
        ("FTTransformer", ft_mod, PROJECT_ROOT / "results" / "logs" / "ft_surrogate_cic2017" / f"ft_seed{args.seed}.json")
    )

    import time as _time
    t_cfm0 = _time.perf_counter()
    cfm_pcap = PROJECT_ROOT / "data" / "processed_pcaps" / "cic2017_tier1" / "cic2017_tier1_test_mal_combined.pcap"
    if cfm_pcap.exists():
        df_cfm = extract_pcap_to_df(cfm_pcap, spec, Path("/tmp/protoguard_cfm_bench"))
        cfm_wall_s = _time.perf_counter() - t_cfm0
        n_cfm_flows = max(1, len(df_cfm))
        cfm_overhead = {
            "n_flows": int(n_cfm_flows),
            "wall_seconds": float(cfm_wall_s),
            "ms_per_flow": float((cfm_wall_s * 1000.0) / float(n_cfm_flows)),
            "flows_per_sec": float(n_cfm_flows / max(cfm_wall_s, 1e-9)),
        }
    else:
        cfm_overhead = None

    lat_results: dict[str, Any] = {}
    for name, mod, log_p in latency_models:
        train_sec = None
        if log_p is not None and log_p.exists():
            with log_p.open("r", encoding="utf-8") as handle:
                train_sec = json.load(handle).get("train_seconds")
        size_info = count_model_size(mod)
        cpu_lat = benchmark_cpu_single_flow(mod, x1_np, n_warmup=200, n_iters=args.n_cpu_iters)
        cpu_batch = benchmark_cpu_batch_throughput(mod, xb_256, n_threads=8, n_warmup=20, n_iters=100)
        gpu_lat = benchmark_gpu_batch_throughput(mod, xb_256, device=device, n_warmup=50, n_iters=args.n_gpu_iters)
        if not isinstance(mod, LightGBMAdvClassifier):
            mod.cpu()
            torch.cuda.empty_cache()
        lat_results[name] = {
            "model_size": size_info,
            "train_seconds": float(train_sec) if train_sec is not None else None,
            "cpu_single_flow_omp1": cpu_lat,
            "cpu_batch_256_8threads": cpu_batch,
            "batch_256_throughput": gpu_lat,
            "end_to_end_ms_per_flow_with_cfm": (
                float(cpu_lat["median_ms"] + cfm_overhead["ms_per_flow"]) if cfm_overhead else None
            ),
        }
        print(
            f"[Latency {name:16s}] CPU_1t={cpu_lat['median_ms']:.3f}ms "
            f"CPU_8t_b256={cpu_batch['flows_per_sec']:.0f}fps | "
            f"batch256={gpu_lat['flows_per_sec']:.1f} flows/s ({gpu_lat['device']})",
            flush=True,
        )

    lat_out = PROJECT_ROOT / "results" / "logs" / "latency_overhead_cic2017.json"
    with lat_out.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": "cic2017",
                "seed": args.seed,
                "omp_threads": 1,
                "cicflowmeter_extraction_overhead": cfm_overhead,
                "models": lat_results,
            },
            handle,
            indent=2,
        )
    print(f"Saved latency report to {lat_out}", flush=True)

    if args.skip_shap and args.skip_lpcv:
        return 0

    # =========================================================================
    # Part B: RQ7 SHAP Attribution Shift
    # =========================================================================
    rng = np.random.default_rng(2025)
    bg_idx = rng.choice(len(train_ds), size=min(args.shap_bg_n, len(train_ds)), replace=False)
    x_bg_dev = train_ds.x[bg_idx].to(device=device, dtype=torch.float32)
    x_mal_500 = _select_stratified_mal(strat_ds.x, strat_ds.y.numpy(), total_n=args.shap_mal_n, seed=2025)
    gmap = _node_group_map(spec)

    shap_methods = ["Undefended", "TRADES", "CPGD-AT", "ProtoGuard"]
    shap_payload: dict[str, Any] = {}
    for m_name in shap_methods:
        slug = SLUG_MAP[m_name]
        mod = _build_neural_architecture(m_name, norm, spec, num_classes, train_cfg)
        mod.load_state_dict(torch.load(ckpt_dir / f"{slug}_seed{args.seed}.pt", map_location=device, weights_only=True))
        wrapped = _MaliciousProbWrapper(mod, benign_idx=benign_idx).to(device).eval()

        explainer = shap.GradientExplainer(wrapped, x_bg_dev)
        sv_chunks: list[np.ndarray] = []
        for s0 in range(0, x_mal_500.shape[0], 100):
            xb = x_mal_500[s0 : s0 + 100].to(device=device, dtype=torch.float32)
            sv = explainer.shap_values(xb)
            if isinstance(sv, list):
                sv = sv[0]
            sv_arr = np.asarray(sv, dtype=np.float64)
            if sv_arr.ndim == 3:
                sv_arr = sv_arr[:, :, 0]
            sv_chunks.append(sv_arr)
        sv_all = np.concatenate(sv_chunks, axis=0)
        mean_abs = np.mean(np.abs(sv_all), axis=0)
        total_imp = float(np.sum(mean_abs))

        order = np.argsort(-mean_abs)
        top15 = [
            {
                "rank": int(r + 1),
                "feature": spec.feature_names[int(idx)],
                "group": gmap[spec.feature_names[int(idx)]],
                "mean_abs_shap": float(mean_abs[int(idx)]),
                "share": float(mean_abs[int(idx)] / max(total_imp, 1e-12)),
            }
            for r, idx in enumerate(order[:15])
        ]

        group_totals: dict[str, float] = {
            "immutable": 0.0,
            "env": 0.0,
            "action_monotonic": 0.0,
            "action_shape": 0.0,
            "deterministic_dep": 0.0,
        }
        for j, fname in enumerate(spec.feature_names):
            group_totals[gmap[fname]] += float(mean_abs[j])
        group_shares = {k: float(v / max(total_imp, 1e-12)) for k, v in group_totals.items()}
        group_shares["mutable_total"] = float(
            group_shares["action_monotonic"] + group_shares["action_shape"] + group_shares["deterministic_dep"]
        )

        shap_payload[m_name] = {
            "n_samples": int(sv_all.shape[0]),
            "n_background": int(x_bg_dev.shape[0]),
            "total_mean_abs_shap": total_imp,
            "group_shares": group_shares,
            "top15_features": top15,
            "all_features_mean_abs_shap": {spec.feature_names[j]: float(mean_abs[j]) for j in range(len(spec.feature_names))},
        }
        print(
            f"[SHAP {m_name:11s}] imm={group_shares['immutable']:.3f} env={group_shares['env']:.3f} "
            f"mut_tot={group_shares['mutable_total']:.3f} (top1={top15[0]['feature']})",
            flush=True,
        )
        del wrapped, mod, explainer
        torch.cuda.empty_cache()

    shap_out = PROJECT_ROOT / "results" / "logs" / "shap_attribution_cic2017.json"
    with shap_out.open("w", encoding="utf-8") as handle:
        json.dump({"dataset": "cic2017", "seed": args.seed, "methods": shap_payload}, handle, indent=2)
    print(f"Saved SHAP attribution report to {shap_out}", flush=True)

    # =========================================================================
    # Part C: LPCV Pipeline Integrity Extension Benign Rejection Rate
    # =========================================================================
    cic_b_mask = test_ds.y.numpy() == benign_idx
    cic_b_x = test_ds.x[cic_b_mask].numpy()
    n_b_cic = int(cic_b_x.shape[0])
    cic_rep = build_repair_operator(spec, compile_cuda=False)
    sat_cic = cic_rep.check_satisfaction(pd.DataFrame(cic_b_x, columns=spec.feature_names))
    n_rej_cic = int(round((1.0 - float(sat_cic["overall_all_rules_pass_rate"])) * n_b_cic))
    cic_ci = exact_binomial_ci(n_rej_cic, n_b_cic, confidence=0.95)

    with (PROJECT_ROOT / "configs" / "unsw_nb15.yaml").open("r", encoding="utf-8") as handle:
        unsw_cfg = yaml.safe_load(handle)
    unsw_spec = load_fd_dag(PROJECT_ROOT / unsw_cfg["dataset"]["fd_dag_config"])
    unsw_splits_dir = PROJECT_ROOT / unsw_cfg["dataset"]["splits_dir"]
    with (unsw_splits_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
        unsw_meta = json.load(handle)
    unsw_splits = np.load(unsw_splits_dir / "splits.npz")
    unsw_test_ds = ParquetFlowDataset(PROJECT_ROOT / unsw_cfg["dataset"]["parquet_path"], unsw_spec.feature_names, indices=unsw_splits["test_idx"])
    unsw_b_mask = unsw_test_ds.y.numpy() == int(unsw_meta["benign_label_id"])
    unsw_b_x = unsw_test_ds.x[unsw_b_mask].numpy()
    n_b_unsw = int(unsw_b_x.shape[0])
    unsw_rep = build_repair_operator(unsw_spec, compile_cuda=False)
    sat_unsw = unsw_rep.check_satisfaction(pd.DataFrame(unsw_b_x, columns=unsw_spec.feature_names))
    n_rej_unsw = int(round((1.0 - float(sat_unsw["overall_all_rules_pass_rate"])) * n_b_unsw))
    unsw_ci = exact_binomial_ci(n_rej_unsw, n_b_unsw, confidence=0.95)

    lpcv_payload = {
        "cic2017_test_benign": {
            "n_benign_test": n_b_cic,
            "n_rejected": n_rej_cic,
            "benign_rejection_rate": float(n_rej_cic) / float(n_b_cic),
            "rejection_rate_95pct_ci": cic_ci,
            "per_rule_pass_rates": sat_cic,
        },
        "unsw_nb15_test_benign": {
            "n_benign_test": n_b_unsw,
            "n_rejected": n_rej_unsw,
            "benign_rejection_rate": float(n_rej_unsw) / float(n_b_unsw),
            "rejection_rate_95pct_ci": unsw_ci,
            "per_rule_pass_rates": sat_unsw,
        },
    }
    lpcv_out = PROJECT_ROOT / "results" / "logs" / "lpcv_benign_rejection.json"
    with lpcv_out.open("w", encoding="utf-8") as handle:
        json.dump(lpcv_payload, handle, indent=2)
    print(
        f"[LPCV Benign Rejection] CIC17={lpcv_payload['cic2017_test_benign']['benign_rejection_rate']:.5f} "
        f"({n_rej_cic}/{n_b_cic}) | UNSW15={lpcv_payload['unsw_nb15_test_benign']['benign_rejection_rate']:.5f} "
        f"({n_rej_unsw}/{n_b_unsw})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
