"""Stage 3 (v0.7): Refresh ONLY ProtoGuard entries in Tier-1 regimes/adaptive, Cost Curves, RQ1, Latency, SHAP."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import shap
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_latency_shap_lpcv import _MaliciousProbWrapper, _node_group_map, _select_stratified_mal
from scripts.run_main_benchmark import _build_neural_architecture, _predict_probs_batched, _select_caa_subset
from scripts.run_problem_space_and_cost import _compute_cost_stats, _load_frozen_models
from scripts.run_rq1_threat_realism import (
    _audit_physical_violations,
    _symmetric_constrained_pgd_attack,
    _unconstrained_pgd_attack,
)
from scripts.run_secondary_and_diagnostics import (
    _calibrate_model_tau,
    _evasion_on_subset,
    _run_cpgd_restart_curve,
)
from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_caa_attack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.latency import (
    benchmark_cpu_batch_throughput,
    benchmark_cpu_single_flow,
    benchmark_gpu_batch_throughput,
    count_model_size,
)
from src.eval.metrics import compute_evasion_metrics, compute_union_evasion
from src.models.backbones import FTTransformer, MLP
from src.models.norm import FixedAffineNorm
from src.problem_space.cfm_wrapper import extract_pcap_to_df
from src.problem_space.tier1_scapy import (
    canon_pair_from_5tuple,
    evaluate_tier1_closure,
    rewrite_pcap_fwd_only,
)
from src.utils import configure_runtime


def refresh_tier1_regimes_and_adaptive(
    mod: torch.nn.Module,
    tau: float,
    spec: Any,
    repair_op: Any,
    cpu_rep: Any,
    norm: FixedAffineNorm,
    train_cfg: dict[str, Any],
    benign_idx: int,
    device: torch.device,
    eval_bs: int,
    seed: int = 42,
) -> None:
    tier1_dir = PROJECT_ROOT / "data" / "processed_pcaps" / "cic2017_tier1"
    orig_pcap = tier1_dir / "cic2017_tier1_test_mal_combined.pcap"
    manifest = json.loads((tier1_dir / "manifest.json").read_text(encoding="utf-8"))
    flow_label_map = {
        canon_pair_from_5tuple(r["src_ip"], r["src_port"], r["dst_ip"], r["dst_port"], 6): str(r["label"])
        for r in manifest["flows"]
    }
    wdir = Path("/tmp/protoguard_v07_tier1_closure")
    wdir.mkdir(parents=True, exist_ok=True)

    t1_p = PROJECT_ROOT / "results" / "logs" / "tier1_pcap_closure.json"
    t1 = json.loads(t1_p.read_text(encoding="utf-8"))

    # 1. Regimes (Low / Moderate / High)
    tier1_budgets = [
        ("low_budget", 0.05, 64, 0),
        ("moderate_budget", 0.20, 256, 0),
        ("high_budget", 0.60, 512, 0),
    ]
    for reg_name, delay_s, pad_b, extra_n in tier1_budgets:
        adv_pcap = wdir / f"tier1_adv_{reg_name}.pcap"
        if not adv_pcap.exists():
            rewrite_pcap_fwd_only(
                in_pcap=orig_pcap,
                out_pcap=adv_pcap,
                delay_s_per_pkt=delay_s,
                pad_bytes_per_pkt=pad_b,
                extra_fwd_pkts=extra_n,
                mtu=1500,
                max_flow_dur_s=115.0,
            )
        cl = evaluate_tier1_closure(
            orig_pcap=orig_pcap,
            adv_pcap=adv_pcap,
            models={"ProtoGuard": mod},
            taus={"ProtoGuard": tau},
            spec=spec,
            repair_op=cpu_rep,
            work_dir=wdir / f"cfm_{reg_name}",
            benign_idx=benign_idx,
            flow_label_map=flow_label_map,
        )
        t1["regimes"][reg_name]["closure_metrics"]["models"]["ProtoGuard"] = cl["models"]["ProtoGuard"]
        print(f"[Tier-1 {reg_name}] ProtoGuard J/T={cl['models']['ProtoGuard']['J_over_T']*100:.2f}%", flush=True)

    # 2. Adaptive C-PGD -> Scapy PCAP closure for ProtoGuard
    df_orig = extract_pcap_to_df(orig_pcap, spec, wdir / "cfm_orig_adap")
    x_orig_np = df_orig[list(spec.feature_names)].to_numpy(dtype=np.float32)
    x_orig_t = torch.from_numpy(x_orig_np).to(device)
    step_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)
    step_configs = [(True, 0.01), (True, 0.05), (True, 0.25), (True, 1.0), (False, 0.02)]
    sc_clean = 1.0 - _predict_probs_batched(mod, x_orig_t.cpu(), device, eval_bs)[:, benign_idx]
    best_scores = np.full(len(df_orig), np.inf, dtype=np.float64)
    best_adv_t = x_orig_t.cpu().clone()
    for r_idx, (r_init, s_scale) in enumerate(step_configs):
        cpgd = DirectionAwareCPGD(
            model=mod, repair_op=repair_op, benign_idx=benign_idx, budget_cfg=repair_op.default_budget,
            steps=40, step_size=step_vec, n_restarts=1, objective="margin", random_init=r_init,
            use_feasible_scale=True, projected_grad=False, step_scale=s_scale, seed=seed + r_idx,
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

    i_dur = spec.index("Flow Duration")
    i_sfwd = spec.index("Total Length of Fwd Packet")
    i_nfwd = spec.index("Total Fwd Packet")
    i_act_data = spec.index("Fwd Act Data Pkts")
    per_flow_params: dict[tuple[Any, Any], tuple[float, int]] = {}
    for i in range(len(df_orig)):
        row = df_orig.iloc[i]
        ck = canon_pair_from_5tuple(str(row["Src IP"]), int(float(row["Src Port"])), str(row["Dst IP"]), int(float(row["Dst Port"])), int(float(row["Protocol"])))
        n_fwd = max(1, int(round(float(x_orig_np[i, i_nfwd]))))
        n_data = max(1, int(round(float(x_orig_np[i, i_act_data]))))
        d_dur_s = max(0.0, float(best_adv_np[i, i_dur] - x_orig_np[i, i_dur]) / 1e6)
        d_bytes = max(0.0, float(best_adv_np[i, i_sfwd] - x_orig_np[i, i_sfwd]))
        per_flow_params[ck] = (d_dur_s / float(max(1, n_fwd - 1)) if n_fwd >= 2 else 0.0, int(round(d_bytes / float(n_data))))

    adv_adap_pcap = wdir / "tier1_adv_adaptive_protoguard.pcap"
    rw_adap = rewrite_pcap_fwd_only(orig_pcap, adv_adap_pcap, per_flow_params=per_flow_params, max_flow_dur_s=115.0, mtu=1500)
    cl_adap = evaluate_tier1_closure(
        orig_pcap=orig_pcap, adv_pcap=adv_adap_pcap, models={"ProtoGuard": mod}, taus={"ProtoGuard": tau},
        spec=spec, repair_op=cpu_rep, work_dir=wdir / "cfm_adaptive_protoguard", benign_idx=benign_idx,
        flow_label_map=flow_label_map, x_target_adv=best_adv_np,
    )
    t1["adaptive_cpgd_closure"]["ProtoGuard"] = {
        "feature_space_DR_clean": float(d_clean_fs) / float(len(df_orig)),
        "feature_space_ER_all": er_all_fs,
        "feature_space_ER_cond": er_cond_fs,
        "rewriter_stats": rw_adap,
        "closure_metrics": cl_adap,
    }
    t1_p.write_text(json.dumps(t1, indent=2), encoding="utf-8")
    print(f"[Tier-1 Adaptive ProtoGuard] FS_ER={er_all_fs*100:.2f}% -> PS J/T={cl_adap['models']['ProtoGuard']['J_over_T']*100:.2f}%", flush=True)


def refresh_cost_curves(
    mod: torch.nn.Module,
    tau: float,
    spec: Any,
    repair_op: Any,
    norm: FixedAffineNorm,
    split_meta: dict[str, Any],
    strat_x: torch.Tensor,
    strat_y: np.ndarray,
    benign_idx: int,
    class_weights_pop: dict[int, int],
    train_cfg: dict[str, Any],
    device: torch.device,
    eval_bs: int,
    seed: int = 42,
) -> None:
    cost_p = PROJECT_ROOT / "results" / "logs" / "evasion_cost_curves_cic2017.json"
    cost_d = json.loads(cost_p.read_text(encoding="utf-8"))
    strat_x_np = strat_x.numpy()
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
                    model=mod, repair_op=repair_op, benign_idx=benign_idx, budget_cfg=bcfg,
                    steps=40, step_size=step_size_vec, n_restarts=1, objective="margin", random_init=r_init,
                    use_feasible_scale=True, projected_grad=False, step_scale=s_scale, seed=seed + r_idx,
                )
                cand_cpu = cpgd.attack(strat_dev).cpu()
                sc_cand = 1.0 - _predict_probs_batched(mod, cand_cpu, device, eval_bs)[:, benign_idx]
                better = sc_cand < best_scores
                if better.any():
                    best_scores = np.where(better, sc_cand, best_scores)
                    best_adv_t[torch.from_numpy(better)] = cand_cpu[torch.from_numpy(better)]
            best_adv = best_adv_t

        em_all = compute_evasion_metrics(strat_y, clean_scores, best_scores, tau=tau, benign_idx=benign_idx, class_weights_pop=strat_pop)
        em_dos = compute_evasion_metrics(strat_y[dos_mask], clean_scores[dos_mask], best_scores[dos_mask], tau=tau, benign_idx=benign_idx, class_weights_pop=dos_pop)
        c_stats = _compute_cost_stats(strat_x_np, best_adv.numpy(), spec)
        if first_50_all == "not_reached_in_tested_range" and em_all["ER_all"] >= 0.5:
            first_50_all = float(scale)
        if first_50_dos == "not_reached_in_tested_range" and em_dos["ER_all"] >= 0.5:
            first_50_dos = float(scale)
        curves.append({
            "budget_scale": float(scale),
            "ER_all": float(em_all["ER_all"]),
            "ER_all_micro_pop": float(em_all["ER_all_micro_pop"]),
            "ER_dos": float(em_dos["ER_all"]),
            "ER_dos_micro_pop": float(em_dos["ER_all_micro_pop"]),
            **c_stats,
        })
    cost_d["methods"]["ProtoGuard"] = {
        "first_budget_reaching_50pct_ER_all": first_50_all,
        "first_budget_reaching_50pct_ER_dos": first_50_dos,
        "levels": curves,
    }
    cost_p.write_text(json.dumps(cost_d, indent=2), encoding="utf-8")
    print(f"[Cost Curves ProtoGuard] ER_all={[round(x['ER_all']*100, 2) for x in curves]}", flush=True)


def refresh_rq1(
    mod: torch.nn.Module,
    tau: float,
    spec: Any,
    repair_op: Any,
    cpu_rep: Any,
    norm: FixedAffineNorm,
    strat_x: torch.Tensor,
    strat_y: np.ndarray,
    benign_idx: int,
    class_weights_pop: dict[int, int],
    train_cfg: dict[str, Any],
    n_b_cal: int,
    device: torch.device,
    eval_bs: int,
    seed: int = 42,
) -> None:
    """Mirror scripts/run_rq1_threat_realism.py exactly, but only for ProtoGuard."""
    rq1_p = PROJECT_ROOT / "results" / "logs" / "rq1_threat_realism_cic2017.json"
    rq1 = json.loads(rq1_p.read_text(encoding="utf-8"))
    eps_norm = float(rq1.get("eps_norm_unconstrained_and_symmetric", 0.5))
    steps = int(rq1.get("steps", 100))
    restarts = 10
    strat_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(strat_y)}
    strat_dev = strat_x.to(device)
    strat_x_np = strat_x.numpy()
    clean_sc = 1.0 - _predict_probs_batched(mod, strat_x, device, eval_bs)[:, benign_idx]
    step_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    adv_dag_dev = DirectionAwareCPGD(
        model=mod, repair_op=repair_op, benign_idx=benign_idx, steps=steps, step_size=step_vec,
        n_restarts=restarts, objective="margin", use_feasible_scale=True,
        projected_grad=False, seed=seed,
    ).attack(strat_dev).detach()
    adv_dag = adv_dag_dev.cpu()

    with torch.no_grad():
        lo_d, hi_d, _ = repair_op.feasible_delta_bounds(strat_dev)
        bound_hw = torch.maximum(lo_d.abs(), hi_d.abs())
        dag_hw = (adv_dag_dev - strat_dev).abs()
        base_hw = eps_norm * norm.scale.to(device=device, dtype=torch.float32).reshape(1, -1)
        nested_hw = torch.maximum(base_hw, torch.maximum(bound_hw, dag_hw)) + 1e-4

    adv_sym_dev = _symmetric_constrained_pgd_attack(
        mod, strat_dev, nested_hw, spec, benign_idx, steps=steps, n_restarts=restarts,
        warm_start=adv_dag_dev, seed=seed,
    )
    adv_sym = adv_sym_dev.cpu()
    adv_unc = _unconstrained_pgd_attack(
        mod, strat_dev, nested_hw, benign_idx, steps=steps, n_restarts=restarts,
        warm_start=adv_sym_dev, seed=seed,
    ).cpu()

    threats: dict[str, Any] = {}
    for t_name, adv_cpu in (
        ("Unconstrained_PGD_Linf", adv_unc),
        ("Symmetric_Constrained_NoDAG", adv_sym),
        ("FD_DAG_v4_CPGD", adv_dag),
    ):
        adv_sc = 1.0 - _predict_probs_batched(mod, adv_cpu, device, eval_bs)[:, benign_idx]
        em = compute_evasion_metrics(strat_y, clean_sc, adv_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=strat_pop)
        viol, _ = _audit_physical_violations(strat_x_np, adv_cpu.numpy(), spec, cpu_rep)
        threats[t_name] = {
            "feature_space_evasion": {
                "DR_clean": float(em["DR_clean"]),
                "ER_conditional": em["ER_conditional"],
                "ER_all": float(em["ER_all"]),
                "ER_all_micro_pop": float(em["ER_all_micro_pop"]),
                "ER_all_macro_pop": float(em["ER_all_macro_pop"]),
            },
            "physical_validity_audit": viol,
            "valid_all_rules_pass_rate": float(viol["fd_dag_overall_pass_rate"]),
        }
    er_unc = threats["Unconstrained_PGD_Linf"]["feature_space_evasion"]["ER_all"]
    er_sym = threats["Symmetric_Constrained_NoDAG"]["feature_space_evasion"]["ER_all"]
    er_dag = threats["FD_DAG_v4_CPGD"]["feature_space_evasion"]["ER_all"]
    assert er_unc + 0.005 >= er_sym, f"RQ1 nesting violation: unc={er_unc} < sym={er_sym}"
    assert er_sym + 0.005 >= er_dag, f"RQ1 nesting violation: sym={er_sym} < dag={er_dag}"

    rq1["methods"]["ProtoGuard"] = {
        "seed": int(seed),
        "tau_0.1pct": float(tau),
        "n_b_cal": int(n_b_cal),
        "threats": threats,
    }
    rq1_p.write_text(json.dumps(rq1, indent=2), encoding="utf-8")
    print(f"[RQ1 ProtoGuard] ER_all unc/sym/dag = {er_unc*100:.2f}/{er_sym*100:.2f}/{er_dag*100:.2f}%", flush=True)


def refresh_latency_and_shap(
    mod: torch.nn.Module,
    mlp_pg: torch.nn.Module,
    spec: Any,
    train_ds: ParquetFlowDataset,
    test_ds: ParquetFlowDataset,
    strat_ds: ParquetFlowDataset,
    benign_idx: int,
    device: torch.device,
) -> None:
    main17 = json.loads((PROJECT_ROOT / "results" / "logs" / "main_cic2017_summary.json").read_text(encoding="utf-8"))
    lat_p = PROJECT_ROOT / "results" / "logs" / "latency_overhead_cic2017.json"
    lat = json.loads(lat_p.read_text(encoding="utf-8"))
    cfm_ms = float((lat.get("cicflowmeter_extraction_overhead") or {}).get("ms_per_flow", 0.0))

    x1_np = test_ds.x[0].numpy()
    xb_256 = test_ds.x[:256]

    for name, m_obj, tr_sec in (
        ("ProtoGuard", mod.cpu(), float(main17["methods"]["ProtoGuard"]["train_seconds_mean"])),
        ("MLP_ProtoGuard", mlp_pg.cpu(), float(json.loads((PROJECT_ROOT / "results/logs/mlp_cic2017/protoguard_seed42.json").read_text(encoding="utf-8"))["train_seconds"])),
    ):
        size_info = count_model_size(m_obj)
        cpu_lat = benchmark_cpu_single_flow(m_obj, x1_np, n_warmup=200, n_iters=2000)
        cpu_batch = benchmark_cpu_batch_throughput(m_obj, xb_256, n_threads=8, n_warmup=20, n_iters=100)
        gpu_lat = benchmark_gpu_batch_throughput(m_obj, xb_256, device=device, n_warmup=50, n_iters=500)
        m_obj.cpu()
        torch.cuda.empty_cache()
        lat["models"][name] = {
            "model_size": size_info,
            "train_seconds": tr_sec,
            "cpu_single_flow_omp1": cpu_lat,
            "cpu_batch_256_8threads": cpu_batch,
            "batch_256_throughput": gpu_lat,
            "end_to_end_ms_per_flow_with_cfm": float(cpu_lat["median_ms"] + cfm_ms),
        }
    lat_p.write_text(json.dumps(lat, indent=2), encoding="utf-8")
    print(f"[Latency] Updated ProtoGuard & MLP_ProtoGuard in {lat_p}", flush=True)

    # SHAP GradientExplainer for ProtoGuard
    rng = np.random.default_rng(2025)
    bg_idx = rng.choice(len(train_ds), size=min(200, len(train_ds)), replace=False)
    x_bg_dev = train_ds.x[bg_idx].to(device=device, dtype=torch.float32)
    x_mal_500 = _select_stratified_mal(strat_ds.x, strat_ds.y.numpy(), total_n=500, seed=2025)
    gmap = _node_group_map(spec)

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
    total_abs = float(np.sum(mean_abs))

    group_sums = {"immutable": 0.0, "env": 0.0, "action_monotonic": 0.0, "action_shape": 0.0, "deterministic_dep": 0.0}
    feat_map: dict[str, float] = {}
    for fname, val in zip(spec.feature_names, mean_abs):
        v = float(val)
        feat_map[fname] = v
        grp = gmap.get(fname, "env")
        group_sums[grp] += v

    top15 = [
        {"feature": f, "mean_abs_shap": v, "group": gmap.get(f, "env")}
        for f, v in sorted(feat_map.items(), key=lambda kv: kv[1], reverse=True)[:15]
    ]
    sh_p = PROJECT_ROOT / "results" / "logs" / "shap_attribution_cic2017.json"
    sh_d = json.loads(sh_p.read_text(encoding="utf-8"))
    sh_d["methods"]["ProtoGuard"] = {
        "n_samples": int(x_mal_500.shape[0]),
        "n_background": int(x_bg_dev.shape[0]),
        "total_mean_abs_shap": total_abs,
        "group_shares": {k: float(v / max(total_abs, 1e-12)) for k, v in group_sums.items()},
        "top15_features": top15,
        "all_features_mean_abs_shap": feat_map,
    }
    sh_p.write_text(json.dumps(sh_d, indent=2), encoding="utf-8")
    print(f"[SHAP ProtoGuard] Updated {sh_p}", flush=True)


def refresh_rq3_diagnostics(
    mod_pg: torch.nn.Module,
    tau_pg: float,
    mlp_pg: torch.nn.Module,
    spec: Any,
    repair_op: Any,
    cpu_rep: Any,
    norm: FixedAffineNorm,
    train_ds: ParquetFlowDataset,
    cal_x_benign: torch.Tensor,
    strat_ds: ParquetFlowDataset,
    benign_idx: int,
    num_classes: int,
    class_weights_pop: dict[int, int],
    train_cfg: dict[str, Any],
    device: torch.device,
    eval_bs: int,
    seed: int = 42,
) -> None:
    rq3_p = PROJECT_ROOT / "results" / "logs" / "rq3_diagnostics_cic2017.json"
    rq3 = json.loads(rq3_p.read_text(encoding="utf-8"))

    strat_x, strat_y = strat_ds.x, strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, _ = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    caa_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(caa_sub_y)}
    caa_sub_dev = caa_sub_x.to(device)
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()
    step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    models_s42: dict[str, tuple[torch.nn.Module, int, float]] = {}
    for m_name in ("Undefended", "TRADES", "CPGD-AT", "ProtoGuard"):
        if m_name == "ProtoGuard":
            models_s42["ResNet1D_ProtoGuard"] = (mod_pg, eval_bs, tau_pg)
        else:
            mods, taus = _load_frozen_models([m_name], seed, norm, spec, num_classes, train_cfg, device)
            models_s42[f"ResNet1D_{m_name}"] = (mods[m_name], eval_bs, taus[m_name])

    mlp_pg_dev = mlp_pg.to(device).eval()
    models_s42["MLP_ProtoGuard"] = (mlp_pg_dev, eval_bs, _calibrate_model_tau(mlp_pg_dev, cal_x_benign, benign_idx, device, eval_bs, 0.001))

    ft_eval_bs = min(1024, eval_bs)
    ft_mod = FTTransformer(norm=norm, in_dim=len(spec.feature_names), num_classes=num_classes, d_token=64, n_heads=4, n_layers=3, dropout=0.1)
    ft_mod.load_state_dict(torch.load(PROJECT_ROOT / "results/checkpoints/ft_surrogate_cic2017/ft_seed42.pt", map_location=device, weights_only=True))
    ft_mod = ft_mod.to(device).eval()
    ft_tau = float(rq3["ft_transformer_surrogate"]["tau_0.1pct"])
    models_s42["FTTransformer"] = (ft_mod, ft_eval_bs, ft_tau)

    clean_scores_map = {
        key: 1.0 - _predict_probs_batched(m_obj, caa_sub_x, device=device, batch_size=m_bs)[:, benign_idx]
        for key, (m_obj, m_bs, _) in models_s42.items()
    }

    # Diag 1: 10-restart 50-step convergence curve (ProtoGuard + surrogates)
    strong_adv_cache: dict[str, torch.Tensor] = {}
    for src_key in ("ResNet1D_ProtoGuard", "MLP_ProtoGuard", "FTTransformer"):
        m_obj, m_bs, tau_m = models_s42[src_key]
        res_diag = _run_cpgd_restart_curve(
            model=m_obj, repair_op=repair_op, x_sub_dev=caa_sub_dev,
            clean_scores=clean_scores_map[src_key], y_sub=caa_sub_y, tau=tau_m,
            benign_idx=benign_idx, class_weights_pop=caa_sub_pop,
            step_size_vec=step_size_vec, device=device, eval_bs=m_bs,
            n_restarts=10, steps=50, seed=seed,
        )
        strong_adv_cache[src_key] = res_diag.pop("adv_x_cpu")
        if src_key == "ResNet1D_ProtoGuard":
            rq3["diag1_10restart_50step_convergence"]["ResNet1D_ProtoGuard"] = res_diag

    # Diag 2: 5-level nested physical budget monotonicity for ResNet1D_ProtoGuard
    budget_scales = [0.0, 0.25, 0.5, 1.0, 2.0]
    diag2_configs = [(True, 0.005), (True, 0.02), (True, 0.08), (True, 0.25), (True, 1.0), (False, 0.02)]
    default_budget = dict(repair_op.default_budget)
    levels: list[dict[str, Any]] = []
    cum_best = clean_scores_map["ResNet1D_ProtoGuard"].copy()
    for scale in budget_scales:
        if scale == 0.0:
            scores_lvl = clean_scores_map["ResNet1D_ProtoGuard"].copy()
        else:
            bcfg = {bk: bv * float(scale) for bk, bv in default_budget.items()}
            scores_lvl = np.full(caa_sub_y.shape[0], np.inf, dtype=np.float64)
            for r_idx, (r_init, s_scale) in enumerate(diag2_configs):
                adv_r = DirectionAwareCPGD(
                    model=mod_pg, repair_op=repair_op, benign_idx=benign_idx, budget_cfg=bcfg,
                    steps=40, step_size=step_size_vec, n_restarts=1, objective="margin",
                    random_init=r_init, use_feasible_scale=True, projected_grad=False,
                    step_scale=s_scale, seed=seed + r_idx,
                ).attack(caa_sub_dev).cpu()
                sc_r = 1.0 - _predict_probs_batched(mod_pg, adv_r, device=device, batch_size=eval_bs)[:, benign_idx]
                scores_lvl = np.minimum(scores_lvl, sc_r)
        m_raw = compute_evasion_metrics(caa_sub_y, clean_scores_map["ResNet1D_ProtoGuard"], scores_lvl, tau=tau_pg, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        cum_best = np.minimum(cum_best, scores_lvl)
        m_env = compute_evasion_metrics(caa_sub_y, clean_scores_map["ResNet1D_ProtoGuard"], cum_best, tau=tau_pg, benign_idx=benign_idx, class_weights_pop=caa_sub_pop)
        levels.append({
            "budget_scale": float(scale),
            "raw_ER_all": float(m_raw["ER_all"]),
            "raw_ER_all_micro_pop": float(m_raw["ER_all_micro_pop"]),
            "nested_envelope_ER_all": float(m_env["ER_all"]),
        })
    raw_ers = [lvl["raw_ER_all"] for lvl in levels]
    max_drop = max(0.0, max(raw_ers[i] - raw_ers[i + 1] for i in range(len(raw_ers) - 1)))
    rq3["diag2_nested_budget_monotonicity"]["ResNet1D_ProtoGuard"] = {
        "levels": levels,
        "raw_max_decrease": float(max_drop),
        "monotonic_within_1pct": bool(max_drop <= 0.01),
    }

    # Diag 3: White-box (strong C-PGD + fixed CAA union) vs Score-BB (MoEvA2)
    pg_s42_log = json.loads((PROJECT_ROOT / "results/logs/main_cic2017/protoguard_seed42.json").read_text(encoding="utf-8"))
    x_caa_pg, caa_sec_pg = run_caa_attack(
        model=mod_pg, x_mal_phys=caa_sub_x, repair_op=cpu_rep, spec=spec,
        benign_idx=benign_idx, tau=tau_pg, x_ref=x_ref_np, eps=1.0, steps=40,
        n_restarts=4, n_gen=15, n_offsprings=25, n_jobs=4, seed=seed,
    )
    caa_pg_scores = 1.0 - _predict_probs_batched(mod_pg, torch.from_numpy(x_caa_pg), device, eval_bs)[:, benign_idx]
    cpgd50_pg_scores = 1.0 - _predict_probs_batched(mod_pg, strong_adv_cache["ResNet1D_ProtoGuard"], device, eval_bs)[:, benign_idx]
    union_strong_pg = compute_union_evasion(
        caa_sub_y, clean_scores_map["ResNet1D_ProtoGuard"], {"caa": caa_pg_scores, "cpgd_50x10": cpgd50_pg_scores},
        tau=tau_pg, benign_idx=benign_idx, class_weights_pop=caa_sub_pop,
    )
    cpgd50_er = float(compute_evasion_metrics(caa_sub_y, clean_scores_map["ResNet1D_ProtoGuard"], cpgd50_pg_scores, tau_pg, benign_idx, caa_sub_pop)["ER_all"])
    caa_er = float(compute_evasion_metrics(caa_sub_y, clean_scores_map["ResNet1D_ProtoGuard"], caa_pg_scores, tau_pg, benign_idx, caa_sub_pop)["ER_all"])
    moeva_bb_er = float(pg_s42_log["fpr_0.1pct"]["moeva2_score_bb"]["ER_all"])
    assert float(union_strong_pg["ER_all"]) + 1e-12 >= max(caa_er, cpgd50_er)
    rq3["diag3_whitebox_vs_score_bb"]["ResNet1D_ProtoGuard_seed42"] = {
        "cpgd_20x1_from_main": float(pg_s42_log["fpr_0.1pct"]["cpgd_sub"]["ER_all"]),
        "cpgd_50x10_strong": cpgd50_er,
        "caa_ER_all": float(pg_s42_log["fpr_0.1pct"]["caa"]["ER_all"]),
        "union_20x1_from_main": float(pg_s42_log["fpr_0.1pct"]["union"]["ER_all"]),
        "union_strong_wb_ER_all": float(union_strong_pg["ER_all"]),
        "moeva2_score_bb_ER_all": moeva_bb_er,
        "wb_ge_bb_sanity_pass": bool(float(union_strong_pg["ER_all"]) >= moeva_bb_er - 1e-9),
        "caa_eval_seconds": float(caa_sec_pg),
    }

    # Diag 4: Cross-architecture transfer matrix
    transfer_sources = {
        "CPGD50x10(ResNet1D_ProtoGuard)": strong_adv_cache["ResNet1D_ProtoGuard"],
        "CAA(ResNet1D_ProtoGuard)": torch.from_numpy(x_caa_pg),
        "CPGD50x10(MLP_ProtoGuard)": strong_adv_cache["MLP_ProtoGuard"],
        "CPGD50x10(FTTransformer)": strong_adv_cache["FTTransformer"],
    }
    transfer_matrix: dict[str, dict[str, Any]] = {}
    for src_name, adv_cpu in transfer_sources.items():
        transfer_matrix[src_name] = {}
        for tgt_name, (tgt_mod, tgt_bs, tgt_tau) in models_s42.items():
            m_t = _evasion_on_subset(tgt_mod, adv_cpu, clean_scores_map[tgt_name], caa_sub_y, tgt_tau, benign_idx, caa_sub_pop, device, tgt_bs)
            transfer_matrix[src_name][tgt_name] = {"ER_all": float(m_t["ER_all"]), "ER_all_micro_pop": float(m_t["ER_all_micro_pop"])}
    rq3["diag4_cross_architecture_transfer"] = transfer_matrix

    rq3_p.write_text(json.dumps(rq3, indent=2), encoding="utf-8")
    print(f"[RQ3 ProtoGuard] Updated {rq3_p} | strong_wb={union_strong_pg['ER_all']*100:.2f}% vs moeva2={moeva_bb_er*100:.2f}%", flush=True)


def main() -> int:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    device = configure_runtime(max_threads=8)
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    split_meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])
    class_weights_pop = {int(k): int(v) for k, v in split_meta["class_weights_pop"].items()}
    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    models, taus = _load_frozen_models(["ProtoGuard"], 42, norm, spec, num_classes, train_cfg, device)
    mod_pg = models["ProtoGuard"]
    tau_pg = taus["ProtoGuard"]

    mlp_pg = MLP(norm=norm, in_dim=len(spec.feature_names), num_classes=num_classes, hidden_dims=(256, 256, 128), dropout=0.15)
    mlp_pg.load_state_dict(torch.load(PROJECT_ROOT / "results/checkpoints/mlp_cic2017/protoguard_seed42.pt", map_location="cpu", weights_only=True))
    mlp_pg.eval()

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    n_b_cal = int(json.loads((PROJECT_ROOT / 'results/logs/main_cic2017/protoguard_seed42.json').read_text(encoding='utf-8'))['n_b_cal'])
    refresh_tier1_regimes_and_adaptive(mod_pg, tau_pg, spec, repair_op, cpu_rep, norm, train_cfg, benign_idx, device, eval_bs, seed=42)
    refresh_rq3_diagnostics(mod_pg, tau_pg, mlp_pg, spec, repair_op, cpu_rep, norm, train_ds, cal_x_benign, strat_ds, benign_idx, num_classes, class_weights_pop, train_cfg, device, eval_bs, seed=42)
    refresh_cost_curves(mod_pg, tau_pg, spec, repair_op, norm, split_meta, strat_ds.x, strat_ds.y.numpy(), benign_idx, class_weights_pop, train_cfg, device, eval_bs, seed=42)
    refresh_rq1(mod_pg, tau_pg, spec, repair_op, cpu_rep, norm, strat_ds.x, strat_ds.y.numpy(), benign_idx, class_weights_pop, train_cfg, n_b_cal, device, eval_bs, seed=42)
    refresh_latency_and_shap(mod_pg, mlp_pg, spec, train_ds, test_ds, strat_ds, benign_idx, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
