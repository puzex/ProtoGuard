"""Run feature-space evasion cost curves (Fig. 5), Tier-2 dual-netns testbed, and Tier-1 PCAP closure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scapy.all import rdpcap, wrpcap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import _build_neural_architecture, _predict_probs_batched
from src.attacks.c_pgd import DirectionAwareCPGD
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.metrics import compute_evasion_metrics
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.problem_space.cfm_wrapper import extract_pcap_to_df
from src.problem_space.pcap_subset import extract_cic2017_test_attack_pcaps
from src.problem_space.tier1_scapy import (
    canon_pair_from_5tuple,
    evaluate_tier1_closure,
    rewrite_pcap_fwd_only,
)
from src.problem_space.tier2_runner import run_tier2_dual_netns_suite
from src.utils import configure_runtime

COST_METHODS = ["Undefended", "TRADES", "CPGD-AT", "Feature-Masking", "ProtoGuard"]
TIER2_MODELS = ["Undefended", "TRADES", "CPGD-AT", "Feature-Masking", "LightGBM-Adv", "ProtoGuard"]
SLUG_MAP = {
    "Undefended": "undefended",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "Feature-Masking": "feature_masking",
    "LightGBM-Adv": "lightgbm_adv",
    "ProtoGuard": "protoguard",
}


def _compute_cost_stats(x_orig: np.ndarray, x_adv: np.ndarray, spec: FDDAGSpec) -> dict[str, float]:
    i_dur = spec.index("Flow Duration")
    i_sfwd = spec.index("Total Length of Fwd Packet")
    i_sbwd = spec.index("Total Length of Bwd Packet")

    orig_dur = np.maximum(x_orig[:, i_dur], 1.0)
    adv_dur = np.maximum(x_adv[:, i_dur], orig_dur)
    orig_bytes = np.maximum(x_orig[:, i_sfwd] + x_orig[:, i_sbwd], 1.0)

    r0 = orig_bytes / (orig_dur / 1e6)
    r1 = orig_bytes / (adv_dur / 1e6)
    rate_ret = r1 / np.maximum(r0, 1e-12)
    dur_inf = (adv_dur - orig_dur) / orig_dur
    return {
        "mean_rate_retention_r1_over_r0": float(np.mean(rate_ret)),
        "median_rate_retention_r1_over_r0": float(np.median(rate_ret)),
        "mean_rate_loss": float(np.mean(1.0 - rate_ret)),
        "mean_duration_inflation": float(np.mean(dur_inf)),
        "median_duration_inflation": float(np.median(dur_inf)),
    }


def _load_frozen_models(
    names: list[str],
    seed: int,
    norm: FixedAffineNorm,
    spec: FDDAGSpec,
    num_classes: int,
    train_cfg: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, float]]:
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "main_cic2017"
    models: dict[str, Any] = {}
    taus: dict[str, float] = {}
    for m in names:
        slug = SLUG_MAP[m]
        if m == "LightGBM-Adv":
            models[m] = LightGBMAdvClassifier.load(ckpt_dir / f"{slug}_seed{seed}.joblib")
        else:
            mod = _build_neural_architecture(m, norm, spec, num_classes, train_cfg)
            mod.load_state_dict(torch.load(ckpt_dir / f"{slug}_seed{seed}.pt", map_location=device, weights_only=True))
            models[m] = mod.to(device).eval()
        with (log_dir / f"{slug}_seed{seed}.json").open("r", encoding="utf-8") as handle:
            taus[m] = float(json.load(handle)["tau_0.1pct"])
    return models, taus


def main() -> int:
    parser = argparse.ArgumentParser(description="Run evasion cost curves, Tier-2 netns testbed, and Tier-1 closure.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-pcap-dir", default="/mnt/i/ProtoGuard-data-download/CIC-IDS2017 原始 pcap")
    parser.add_argument("--tier1-cache-dir", default=str(PROJECT_ROOT / "data" / "processed_pcaps" / "cic2017_tier1"))
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--work-dir", default="/tmp/protoguard_phase3_ps")
    parser.add_argument("--skip-cost", action="store_true")
    parser.add_argument("--skip-tier2", action="store_true")
    parser.add_argument("--tier2-only", action="store_true")
    args = parser.parse_args()
    if args.tier2_only:
        args.skip_cost = True

    with (PROJECT_ROOT / "configs" / "cic2017.yaml").open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    device = configure_runtime(max_threads=int(cfg.get("runtime", {}).get("max_threads", 8)))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)

    splits_dir = PROJECT_ROOT / cfg["dataset"]["splits_dir"]
    with (splits_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
        split_meta = json.load(handle)
    splits = np.load(splits_dir / "splits.npz")
    parquet_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["train_idx"])
    strat_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])

    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])
    class_weights_pop = {int(k): int(v) for k, v in split_meta["class_weights_pop"].items()}
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg.get("runtime", {}).get("eval_batch_size", 4096))

    models, taus = _load_frozen_models(TIER2_MODELS, args.seed, norm, spec, num_classes, train_cfg, device)

    # =========================================================================
    # Part A: Feature-Space Evasion Cost Curves (Fig. 5)
    # =========================================================================
    cost_out = PROJECT_ROOT / "results" / "logs" / "evasion_cost_curves_cic2017.json"
    if args.skip_cost and cost_out.exists():
        print(f"Skipping Part A (--skip-cost): using existing {cost_out}", flush=True)
    else:
        strat_x = strat_ds.x
        strat_x_np = strat_x.numpy()
        strat_y = strat_ds.y.numpy()
        strat_dev = strat_x.to(device)
        strat_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(strat_y)}
        dos_ids = {
            int(split_meta["label_map"][lbl])
            for lbl in ("DDoS", "DoS GoldenEye", "DoS Hulk", "DoS Slowhttptest", "DoS Slowloris")
            if lbl in split_meta["label_map"]
        }
        dos_mask = np.isin(strat_y, list(dos_ids))
        dos_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(strat_y[dos_mask])}

        budget_scales = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
        step_configs = [(True, 0.01), (True, 0.05), (True, 0.25), (True, 1.0), (False, 0.02)]
        step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

        cost_curves: dict[str, Any] = {}
        for m_name in COST_METHODS:
            mod = models[m_name]
            tau = taus[m_name]
            clean_scores = 1.0 - _predict_probs_batched(mod, strat_x, device, eval_bs)[:, benign_idx]
            curves: list[dict[str, Any]] = []
            first_50_all: float | str = "not_reached_in_tested_range"
            first_50_dos: float | str = "not_reached_in_tested_range"

            for scale in budget_scales:
                if scale == 0.0:
                    best_adv = strat_x
                    best_scores = clean_scores
                else:
                    bcfg = {bk: bv * float(scale) for bk, bv in repair_op.default_budget.items()}
                    best_scores = np.full(strat_y.shape[0], np.inf, dtype=np.float64)
                    best_adv_t = strat_x.clone()
                    for r_idx, (r_init, s_scale) in enumerate(step_configs):
                        cpgd = DirectionAwareCPGD(
                            model=mod,
                            repair_op=repair_op,
                            benign_idx=benign_idx,
                            budget_cfg=bcfg,
                            steps=40,
                            step_size=step_size_vec,
                            n_restarts=1,
                            objective="margin",
                            random_init=r_init,
                            use_feasible_scale=True,
                            projected_grad=False,
                            step_scale=s_scale,
                            seed=args.seed + r_idx,
                        )
                        cand_cpu = cpgd.attack(strat_dev).cpu()
                        sc_cand = 1.0 - _predict_probs_batched(mod, cand_cpu, device, eval_bs)[:, benign_idx]
                        better = sc_cand < best_scores
                        if better.any():
                            best_scores = np.where(better, sc_cand, best_scores)
                            best_adv_t[torch.from_numpy(better)] = cand_cpu[torch.from_numpy(better)]
                    best_adv = best_adv_t

                em_all = compute_evasion_metrics(
                    strat_y, clean_scores, best_scores, tau=tau, benign_idx=benign_idx, class_weights_pop=strat_pop
                )
                em_dos = compute_evasion_metrics(
                    strat_y[dos_mask],
                    clean_scores[dos_mask],
                    best_scores[dos_mask],
                    tau=tau,
                    benign_idx=benign_idx,
                    class_weights_pop=dos_pop,
                )
                c_stats = _compute_cost_stats(strat_x_np, best_adv.numpy(), spec)
                if first_50_all == "not_reached_in_tested_range" and em_all["ER_all"] >= 0.5:
                    first_50_all = float(scale)
                if first_50_dos == "not_reached_in_tested_range" and em_dos["ER_all"] >= 0.5:
                    first_50_dos = float(scale)

                curves.append(
                    {
                        "budget_scale": float(scale),
                        "ER_all": float(em_all["ER_all"]),
                        "ER_all_micro_pop": float(em_all["ER_all_micro_pop"]),
                        "ER_dos": float(em_dos["ER_all"]),
                        "ER_dos_micro_pop": float(em_dos["ER_all_micro_pop"]),
                        **c_stats,
                    }
                )
            cost_curves[m_name] = {
                "first_budget_reaching_50pct_ER_all": first_50_all,
                "first_budget_reaching_50pct_ER_dos": first_50_dos,
                "levels": curves,
            }
            print(
                f"[Fig5 Cost {m_name:15s}] ER_all={[round(x['ER_all'], 3) for x in curves]} | "
                f"50%_all={first_50_all}, 50%_dos={first_50_dos}",
                flush=True,
            )

        with cost_out.open("w", encoding="utf-8") as handle:
            json.dump({"dataset": "cic2017", "seed": args.seed, "methods": cost_curves}, handle, indent=2)
        print(f"Saved evasion cost curves to {cost_out}", flush=True)

    # =========================================================================
    # Part B: Tier-2 Rootless Linux Dual-Netns Live TCP/IP Testbed
    # =========================================================================
    work_dir = Path(args.work_dir)
    tier2_dir = work_dir / "tier2"
    tier2_out = PROJECT_ROOT / "results" / "logs" / "tier2_testbed_results.json"
    if args.skip_tier2 and tier2_out.exists():
        print(f"Skipping Part B (--skip-tier2): using existing {tier2_out}", flush=True)
        with tier2_out.open("r", encoding="utf-8") as handle:
            tier2_res = json.load(handle)
    else:
        prev_tier2 = {}
        if tier2_out.exists():
            prev_tier2 = json.loads(tier2_out.read_text(encoding="utf-8"))
        tier2_res = run_tier2_dual_netns_suite(
            models=models,
            taus=taus,
            spec=spec,
            repair_op=cpu_rep,
            norm=norm,
            work_dir=tier2_dir,
            benign_idx=benign_idx,
            n_flows_per_scenario=22,
            n_batches=5,
        )
        if "v04_archived_slowloris" in prev_tier2:
            tier2_res["v04_archived_slowloris"] = prev_tier2["v04_archived_slowloris"]
        with tier2_out.open("w", encoding="utf-8") as handle:
            json.dump(tier2_res, handle, indent=2)
        print(f"Saved Tier-2 live testbed results to {tier2_out}", flush=True)
    if args.tier2_only:
        return 0

    # =========================================================================
    # Part C: Tier-1 Scapy Offline PCAP Closure (Real raw PCAPs vs Tier-2 fallback)
    # =========================================================================
    raw_dir = Path(args.raw_pcap_dir)
    complete_pcaps = (
        sorted(p for p in raw_dir.glob("*.pcap") if not p.name.endswith(".downloading"))
        if raw_dir.exists()
        else []
    )

    tier1_dir = work_dir / "tier1"
    tier1_dir.mkdir(parents=True, exist_ok=True)
    flow_label_map: dict[tuple[Any, Any], str] | None = None
    manifest_summary: dict[str, Any] | None = None

    if complete_pcaps:
        manifest = extract_cic2017_test_attack_pcaps(
            raw_pcap_dir=raw_dir,
            raw_csv_dir=PROJECT_ROOT / cfg["dataset"]["raw_csv_dir"],
            parquet_path=parquet_path,
            splits_npz_path=splits_dir / "splits.npz",
            out_dir=Path(args.tier1_cache_dir),
            max_per_class=40,
            seed=args.seed,
            force=args.force_extract,
        )
        orig_combined_pcap = Path(manifest["combined_pcap"])
        pcap_source = "cic2017_raw_pcaps_test_split:Tue+Wed+Thu+Fri"
        flow_label_map = {
            canon_pair_from_5tuple(r["src_ip"], r["src_port"], r["dst_ip"], r["dst_port"], 6): str(r["label"])
            for r in manifest["flows"]
        }
        manifest_summary = {
            k: manifest[k]
            for k in (
                "combined_pcap",
                "raw_pcaps",
                "n_target_flows",
                "n_matched_flows",
                "n_packets_extracted",
                "counts_by_day",
                "counts_by_class",
            )
        }
    else:
        orig_combined_pcap = tier1_dir / "tier1_orig_combined.pcap"
        pcap_source = "tier2_real_linux_tcp_stack_pcaps_pending_cic2017_download"
        base_pcap_inputs = [
            Path(tier2_res["attacks"][atk]["baseline_pcap_path"])
            for atk in ("slowloris_http_dos", "tcp_portscan", "bruteforce_auth")
        ]
        merged_pkts: list[Any] = []
        t_offset = 0.0
        for bp in base_pcap_inputs:
            ps = rdpcap(str(bp))
            if len(ps) == 0:
                continue
            p0_t = float(ps[0].time)
            for pkt in ps[:1500]:
                pc = pkt.copy()
                pc.time = float(pkt.time) - p0_t + t_offset + 1700000000.0
                merged_pkts.append(pc)
            t_offset += max(2.0, float(ps[min(len(ps) - 1, 1499)].time) - p0_t + 2.0)
        wrpcap(str(orig_combined_pcap), merged_pkts)

    tier1_budgets = [
        ("low_budget", 0.05, 64, 0),
        ("moderate_budget", 0.20, 256, 0),
        ("high_budget", 0.60, 512, 0),
    ]
    tier1_regimes: dict[str, Any] = {}
    for reg_name, delay_s, pad_b, extra_n in tier1_budgets:
        adv_pcap = tier1_dir / f"tier1_adv_{reg_name}.pcap"
        rw_stats = rewrite_pcap_fwd_only(
            in_pcap=orig_combined_pcap,
            out_pcap=adv_pcap,
            delay_s_per_pkt=delay_s,
            pad_bytes_per_pkt=pad_b,
            extra_fwd_pkts=extra_n,
            mtu=1500,
            max_flow_dur_s=115.0 if complete_pcaps else None,
        )
        closure = evaluate_tier1_closure(
            orig_pcap=orig_combined_pcap,
            adv_pcap=adv_pcap,
            models=models,
            taus=taus,
            spec=spec,
            repair_op=cpu_rep,
            work_dir=tier1_dir / f"cfm_{reg_name}",
            benign_idx=benign_idx,
            flow_label_map=flow_label_map,
        )
        tier1_regimes[reg_name] = {
            "params": {"delay_s_per_pkt": delay_s, "pad_bytes_per_pkt": pad_b, "extra_fwd_pkts": extra_n},
            "rewriter_stats": rw_stats,
            "closure_metrics": closure,
        }
        print(
            f"[Tier-1 {reg_name}] T={closure['T_orig_flows']} R/T={closure['R_over_T']:.4f} "
            f"splits={closure['flow_1to_many_splits']} FD_DAG={closure['fd_dag_adv_overall_pass_rate']:.4f} "
            f"DR(PG)={closure['models']['ProtoGuard']['DR_clean']:.4f} "
            f"J/T(PG)={closure['models']['ProtoGuard']['J_over_T']:.4f} "
            f"J/T(Undef)={closure['models']['Undefended']['J_over_T']:.4f}",
            flush=True,
        )

    adaptive_cpgd_closure: dict[str, Any] = {}
    if complete_pcaps:
        df_orig_adap = extract_pcap_to_df(orig_combined_pcap, spec, tier1_dir / "orig_cfm_adaptive")
        x_orig_np = df_orig_adap[list(spec.feature_names)].to_numpy(dtype=np.float32)
        x_orig_t = torch.from_numpy(x_orig_np).to(device)
        step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)
        step_configs = [(True, 0.01), (True, 0.05), (True, 0.25), (True, 1.0), (False, 0.02)]
        i_dur = spec.index("Flow Duration")
        i_sfwd = spec.index("Total Length of Fwd Packet")
        i_nfwd = spec.index("Total Fwd Packet")
        i_act_data = spec.index("Fwd Act Data Pkts")

        for m_name in ("Undefended", "TRADES", "CPGD-AT", "ProtoGuard"):
            mod = models[m_name]
            tau = float(taus[m_name])
            sc_clean = 1.0 - _predict_probs_batched(mod, x_orig_t.cpu(), device, eval_bs)[:, benign_idx]
            best_scores = np.full(len(df_orig_adap), np.inf, dtype=np.float64)
            best_adv_t = x_orig_t.cpu().clone()
            for r_idx, (r_init, s_scale) in enumerate(step_configs):
                cpgd = DirectionAwareCPGD(
                    model=mod,
                    repair_op=repair_op,
                    benign_idx=benign_idx,
                    budget_cfg=repair_op.default_budget,
                    steps=40,
                    step_size=step_size_vec,
                    n_restarts=1,
                    objective="margin",
                    random_init=r_init,
                    use_feasible_scale=True,
                    projected_grad=False,
                    step_scale=s_scale,
                    seed=args.seed + r_idx,
                )
                cand_cpu = cpgd.attack(x_orig_t).cpu()
                sc_cand = 1.0 - _predict_probs_batched(mod, cand_cpu, device, eval_bs)[:, benign_idx]
                better = sc_cand < best_scores
                if better.any():
                    best_scores = np.where(better, sc_cand, best_scores)
                    best_adv_t[torch.from_numpy(better)] = cand_cpu[torch.from_numpy(better)]

            best_adv_np = best_adv_t.numpy()
            d_clean_fs = int((sc_clean >= tau).sum())
            h_cond_fs = int(((sc_clean >= tau) & (best_scores < tau)).sum())
            er_all_fs = float((best_scores < tau).mean())
            er_cond_fs = float(h_cond_fs) / float(d_clean_fs) if d_clean_fs > 0 else None

            per_flow_params: dict[tuple[Any, Any], tuple[float, int]] = {}
            for i in range(len(df_orig_adap)):
                row = df_orig_adap.iloc[i]
                canon_i = canon_pair_from_5tuple(
                    str(row["Src IP"]),
                    int(float(row["Src Port"])),
                    str(row["Dst IP"]),
                    int(float(row["Dst Port"])),
                    int(float(row["Protocol"])),
                )
                n_fwd = max(1, int(round(float(x_orig_np[i, i_nfwd]))))
                n_data = max(1, int(round(float(x_orig_np[i, i_act_data]))))
                d_dur_s = max(0.0, float(best_adv_np[i, i_dur] - x_orig_np[i, i_dur]) / 1e6)
                d_bytes = max(0.0, float(best_adv_np[i, i_sfwd] - x_orig_np[i, i_sfwd]))
                delay_i = d_dur_s / float(max(1, n_fwd - 1)) if n_fwd >= 2 else 0.0
                pad_i = int(round(d_bytes / float(n_data)))
                per_flow_params[canon_i] = (delay_i, pad_i)

            adv_adap_pcap = tier1_dir / f"tier1_adv_adaptive_{SLUG_MAP[m_name]}.pcap"
            rw_adap = rewrite_pcap_fwd_only(
                in_pcap=orig_combined_pcap,
                out_pcap=adv_adap_pcap,
                per_flow_params=per_flow_params,
                max_flow_dur_s=115.0,
                mtu=1500,
            )
            cl_adap = evaluate_tier1_closure(
                orig_pcap=orig_combined_pcap,
                adv_pcap=adv_adap_pcap,
                models={m_name: mod},
                taus={m_name: tau},
                spec=spec,
                repair_op=cpu_rep,
                work_dir=tier1_dir / f"cfm_adaptive_{SLUG_MAP[m_name]}",
                benign_idx=benign_idx,
                flow_label_map=flow_label_map,
                x_target_adv=best_adv_np,
            )
            adaptive_cpgd_closure[m_name] = {
                "feature_space_DR_clean": float(d_clean_fs) / float(len(df_orig_adap)),
                "feature_space_ER_all": er_all_fs,
                "feature_space_ER_cond": er_cond_fs,
                "rewriter_stats": rw_adap,
                "closure_metrics": cl_adap,
            }
            print(
                f"[Tier-1 Adaptive {m_name:10s}] FS_ER={er_all_fs:.4f} | "
                f"PS R/T={cl_adap['R_over_T']:.4f} J/T={cl_adap['models'][m_name]['J_over_T']:.4f} "
                f"r1/r0={rw_adap['rate_retention_r1_over_r0']:.4f}",
                flush=True,
            )

    tier1_out = PROJECT_ROOT / "results" / "logs" / "tier1_pcap_closure.json"
    tier1_payload = {
        "pcap_source": pcap_source,
        "seed": args.seed,
        "manifest_summary": manifest_summary,
        "regimes": tier1_regimes,
        "adaptive_cpgd_closure": adaptive_cpgd_closure,
    }
    with tier1_out.open("w", encoding="utf-8") as handle:
        json.dump(tier1_payload, handle, indent=2)
    print(f"Saved Tier-1 PCAP closure results to {tier1_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
