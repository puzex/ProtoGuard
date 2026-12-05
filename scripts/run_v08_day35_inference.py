"""Day 3.5 (v0.8): Pure-inference closure — UNSW matched-FPR curves, aligned Tier-1 dual McNemar + CPGD-AT+EMA, Tier-2 replay, HD-CAT extreme low-FPR, Latency."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from scapy.all import IP, TCP, UDP, rdpcap, wrpcap
from scipy.stats import binomtest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import _build_neural_architecture, _predict_probs_batched, _select_caa_subset
from scripts.run_problem_space_and_cost import _load_frozen_models
from scripts.run_v06_stage0_reeval import _mean_std
from scripts.run_v08_day1_audits import load_cfm_output_df
from src.attacks.c_pgd import DirectionAwareCPGD
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import calibrate_threshold, exact_binomial_ci
from src.eval.latency import (
    benchmark_cpu_batch_throughput,
    benchmark_cpu_single_flow,
    benchmark_gpu_batch_throughput,
    count_model_size,
)
from src.eval.metrics import compute_evasion_metrics, compute_minority_recall, compute_union_evasion
from src.models.norm import FixedAffineNorm
from src.problem_space.cfm_wrapper import extract_pcap_to_df
from src.problem_space.tier1_scapy import (
    _row_tuples,
    canon_pair_from_5tuple,
    evaluate_tier1_closure,
    rewrite_pcap_fwd_only,
)
from src.problem_space.tier2_runner import wilson_ci
from src.utils import configure_runtime


def _load_model_with_slug(
    arch_name: str,
    ckpt_path: Path,
    norm: FixedAffineNorm,
    spec: Any,
    num_classes: int,
    tcfg: dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    mod = _build_neural_architecture(arch_name, copy.deepcopy(norm), spec, num_classes, tcfg).to(device)
    mod.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return mod.eval()


def run_unsw_matched_fpr_curves(device: torch.device) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "unsw_nb15.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))

    test_y_np = test_ds.y.numpy()
    test_b_mask = test_y_np == benign_idx
    fpr_grid = [0.0005, 0.0008, 0.0010, 0.0013, 0.0015, 0.0020, 0.0030, 0.0050]
    seeds = [42, 43, 44, 45, 46]

    model_specs = [
        ("ProtoGuard", "ProtoGuard", "protoguard"),
        ("CPGD-AT", "CPGD-AT", "cpgd_at"),
        ("CPGD-AT+EMA", "CPGD-AT", "cpgd_at_ema"),
    ]
    curves_out: dict[str, Any] = {}
    for disp_m, arch_m, slug in model_specs:
        grid_records: dict[float, list[dict[str, float]]] = {f: [] for f in fpr_grid}
        for s in seeds:
            ckpt_p = PROJECT_ROOT / f"results/checkpoints/main_unsw_nb15/{slug}_seed{s}.pt"
            ps_p = PROJECT_ROOT / f"results/logs/per_sample_eval/unsw_nb15/{slug}_seed{s}.parquet"
            mod = _load_model_with_slug(arch_m, ckpt_p, norm, spec, num_classes, tcfg, device)
            test_probs = _predict_probs_batched(mod, test_ds.x, device, eval_bs)
            test_sc = 1.0 - test_probs[:, benign_idx]
            test_b_sc = test_sc[test_b_mask]

            ps_tbl = pq.read_table(ps_p)
            ps_y = ps_tbl["true_class"].to_numpy()
            ps_clean = ps_tbl["clean_score"].to_numpy()
            ps_caa = ps_tbl["caa_score"].to_numpy()
            ps_cpgd = ps_tbl["cpgd_score"].to_numpy()
            ps_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(ps_y)}

            for tgt_fpr in fpr_grid:
                tau, _, _ = calibrate_threshold(test_b_sc, target_fpr=tgt_fpr)
                actual_fpr = float((test_b_sc >= tau).mean())
                dr_clean = float((test_sc[~test_b_mask] >= tau).mean())
                min_rec = compute_minority_recall(test_y_np, test_probs, tau=tau, benign_idx=benign_idx, minority_classes=minority_classes)
                uni = compute_union_evasion(
                    ps_y, ps_clean, {"caa": ps_caa, "cpgd": ps_cpgd},
                    tau=tau, benign_idx=benign_idx, class_weights_pop=ps_pop,
                )
                grid_records[tgt_fpr].append({
                    "actual_test_fpr": actual_fpr,
                    "DR_clean": dr_clean,
                    "minority_alert_recall": float(min_rec["minority_alert_recall"]),
                    "minority_fine_recall": float(min_rec["minority_fine_recall"]),
                    "union_er_cond": float(uni["ER_conditional"]),
                    "union_er_all": float(uni["ER_all"]),
                    "union_er_cond_micro_pop": float(uni["ER_conditional_micro_pop"]),
                    "union_er_all_micro_pop": float(uni["ER_all_micro_pop"]),
                })

        levels_out = []
        for tgt_fpr in fpr_grid:
            recs = grid_records[tgt_fpr]
            levels_out.append({
                "target_actual_test_fpr": float(tgt_fpr),
                **{k: _mean_std([r[k] for r in recs]) for k in recs[0]},
            })
        curves_out[disp_m] = levels_out
        print(
            f"[UNSW Matched-FPR {disp_m:11s}] @0.10% FPR: DR={levels_out[2]['DR_clean']['mean']*100:.2f}% "
            f"MinF={levels_out[2]['minority_fine_recall']['mean']*100:.2f}% Union_cond={levels_out[2]['union_er_cond']['mean']*100:.2f}%",
            flush=True,
        )

    out_p = PROJECT_ROOT / "results" / "logs" / "v08_unsw_matched_fpr_curves.json"
    out_p.write_text(json.dumps({"dataset": "unsw_nb15", "seeds": seeds, "fpr_grid": fpr_grid, "methods": curves_out}, indent=2), encoding="utf-8")
    print(f"Saved UNSW matched actual-FPR curves to {out_p}", flush=True)


def _exact_mcnemar_pair(ev_a: np.ndarray, ev_b: np.ndarray, event_name: str) -> dict[str, Any]:
    """Exact two-sided McNemar test on aligned 381-flow binary vectors."""
    n11 = int(np.sum(ev_a & ev_b))
    n10 = int(np.sum(ev_a & (~ev_b)))
    n01 = int(np.sum((~ev_a) & ev_b))
    n00 = int(np.sum((~ev_a) & (~ev_b)))
    disc = n10 + n01
    pval = float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "event": event_name,
        "n_paired": int(len(ev_a)),
        "both_true_n11": n11,
        "pg_true_base_false_n10": n10,
        "pg_false_base_true_n01": n01,
        "both_false_n00": n00,
        "discordant_pairs": disc,
        "exact_two_sided_p": pval,
        "pg_rate": float(ev_a.mean()),
        "base_rate": float(ev_b.mean()),
        "diff_pg_minus_base": float(ev_a.mean() - ev_b.mean()),
    }


def run_tier1_aligned_and_cpgd_ema(device: torch.device) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    split_meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]
    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))
    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])

    tier1_dir = PROJECT_ROOT / "data" / "processed_pcaps" / "cic2017_tier1"
    orig_pcap = tier1_dir / "cic2017_tier1_test_mal_combined.pcap"
    manifest = json.loads((tier1_dir / "manifest.json").read_text(encoding="utf-8"))
    flow_label_map = {
        canon_pair_from_5tuple(r["src_ip"], r["src_port"], r["dst_ip"], r["dst_port"], 6): str(r["label"])
        for r in manifest["flows"]
    }

    t1_p = PROJECT_ROOT / "results" / "logs" / "tier1_pcap_closure.json"
    t1 = json.loads(t1_p.read_text(encoding="utf-8"))

    # Load CPGD-AT+EMA seed42 + existing 4 Tier-1 models
    models, taus = _load_frozen_models(["Undefended", "TRADES", "CPGD-AT", "ProtoGuard"], 42, norm, spec, num_classes, train_cfg, device)
    ema_mod = _load_model_with_slug("CPGD-AT", PROJECT_ROOT / "results/checkpoints/main_cic2017/cpgd_at_ema_seed42.pt", norm, spec, num_classes, train_cfg, device)
    ema_tau = float(json.loads((PROJECT_ROOT / "results/logs/main_cic2017/cpgd_at_ema_seed42.json").read_text())["tau_0.1pct"])
    models["CPGD-AT+EMA"] = ema_mod
    taus["CPGD-AT+EMA"] = ema_tau

    wdir = Path("/tmp/protoguard_v08_tier1_ps")
    wdir.mkdir(parents=True, exist_ok=True)

    # 1. Regimes for CPGD-AT+EMA
    for reg_name, delay_s, pad_b, extra_n in (("low_budget", 0.05, 64, 0), ("moderate_budget", 0.20, 256, 0), ("high_budget", 0.60, 512, 0)):
        adv_pcap = wdir / f"tier1_adv_{reg_name}.pcap"
        if not adv_pcap.exists():
            rewrite_pcap_fwd_only(orig_pcap, adv_pcap, delay_s_per_pkt=delay_s, pad_bytes_per_pkt=pad_b, extra_fwd_pkts=extra_n, mtu=1500, max_flow_dur_s=115.0)
        cl = evaluate_tier1_closure(orig_pcap, adv_pcap, {"CPGD-AT+EMA": ema_mod}, {"CPGD-AT+EMA": ema_tau}, spec, cpu_rep, wdir / f"cfm_{reg_name}", benign_idx=benign_idx, flow_label_map=flow_label_map)
        t1["regimes"][reg_name]["closure_metrics"]["models"]["CPGD-AT+EMA"] = cl["models"]["CPGD-AT+EMA"]
        print(f"[Tier-1 {reg_name}] CPGD-AT+EMA J/T={cl['models']['CPGD-AT+EMA']['J_over_T']*100:.2f}%", flush=True)

    # 2. Exact 5-restart adaptive C-PGD protocol across all 5 Tier-1 models -> aligned 381-flow dual-event vectors
    df_orig = extract_pcap_to_df(orig_pcap, spec, wdir / "cfm_orig")
    orig_tuples = _row_tuples(df_orig)
    orig_canons = [canon_pair_from_5tuple(*k) for k in orig_tuples]
    x_orig_np = df_orig[list(spec.feature_names)].to_numpy(dtype=np.float32)
    x_orig_t = torch.from_numpy(x_orig_np).to(device)
    step_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)
    step_configs = [(True, 0.01), (True, 0.05), (True, 0.25), (True, 1.0), (False, 0.02)]
    i_dur, i_sfwd = spec.index("Flow Duration"), spec.index("Total Length of Fwd Packet")
    i_nfwd, i_act_data = spec.index("Total Fwd Packet"), spec.index("Fwd Act Data Pkts")

    det_vectors: dict[str, np.ndarray] = {}
    jt_ev_vectors: dict[str, np.ndarray] = {}

    for m_name in ("ProtoGuard", "CPGD-AT", "CPGD-AT+EMA", "TRADES", "Undefended"):
        mod = models[m_name]
        tau = float(taus[m_name])
        sc_clean = 1.0 - _predict_probs_batched(mod, x_orig_t.cpu(), device, eval_bs)[:, benign_idx]
        best_sc = np.full(len(df_orig), np.inf, dtype=np.float64)
        best_adv_t = x_orig_t.cpu().clone()
        for r_idx, (r_init, s_scale) in enumerate(step_configs):
            cand = DirectionAwareCPGD(
                mod, repair_op, benign_idx, budget_cfg=repair_op.default_budget, steps=40,
                step_size=step_vec, n_restarts=1, objective="margin", random_init=r_init,
                use_feasible_scale=True, projected_grad=False, step_scale=s_scale, seed=42 + r_idx,
            ).attack(x_orig_t).cpu()
            sc_cand = 1.0 - _predict_probs_batched(mod, cand, device, eval_bs)[:, benign_idx]
            better = sc_cand < best_sc
            if better.any():
                best_sc = np.where(better, sc_cand, best_sc)
                best_adv_t[torch.from_numpy(better)] = cand[torch.from_numpy(better)]
        best_adv_np = best_adv_t.numpy()

        per_flow_params: dict[tuple[Any, Any], tuple[float, int]] = {}
        for i, ck in enumerate(orig_canons):
            n_fwd = max(1, int(round(float(x_orig_np[i, i_nfwd]))))
            n_data = max(1, int(round(float(x_orig_np[i, i_act_data]))))
            d_dur_s = max(0.0, float(best_adv_np[i, i_dur] - x_orig_np[i, i_dur]) / 1e6)
            d_bytes = max(0.0, float(best_adv_np[i, i_sfwd] - x_orig_np[i, i_sfwd]))
            per_flow_params[ck] = (d_dur_s / float(max(1, n_fwd - 1)) if n_fwd >= 2 else 0.0, int(round(d_bytes / float(n_data))))

        slug_m = m_name.lower().replace("-", "_").replace("+", "_")
        adv_pcap = wdir / f"tier1_adap_{slug_m}.pcap"
        rw_adap = rewrite_pcap_fwd_only(orig_pcap, adv_pcap, per_flow_params=per_flow_params, max_flow_dur_s=115.0, mtu=1500)
        cfm_dir_m = wdir / f"cfm_adap_{slug_m}"
        cl_adap = evaluate_tier1_closure(
            orig_pcap, adv_pcap, {m_name: mod}, {m_name: tau}, spec, cpu_rep, cfm_dir_m,
            benign_idx=benign_idx, flow_label_map=flow_label_map, x_target_adv=best_adv_np,
        )
        if m_name == "CPGD-AT+EMA":
            d_clean_fs = int((sc_clean >= tau).sum())
            h_cond_fs = int(((sc_clean >= tau) & (best_sc < tau)).sum())
            t1["adaptive_cpgd_closure"]["CPGD-AT+EMA"] = {
                "feature_space_DR_clean": float(d_clean_fs) / float(len(df_orig)),
                "feature_space_ER_all": float((best_sc < tau).mean()),
                "feature_space_ER_cond": float(h_cond_fs) / float(d_clean_fs) if d_clean_fs > 0 else None,
                "rewriter_stats": rw_adap,
                "closure_metrics": cl_adap,
            }

        # Reconstruct exact per-flow realizability + detection vectors matching evaluate_tier1_closure bit-for-bit
        df_adv_m = extract_pcap_to_df(adv_pcap, spec, cfm_dir_m / "adv_cfm_score")
        adv_tuples = _row_tuples(df_adv_m)
        adv_by_key: dict[tuple[str, int, str, int, int], list[int]] = {}
        for j_idx, k in enumerate(adv_tuples):
            adv_by_key.setdefault(k, []).append(j_idx)
        x_adv_m_all = df_adv_m[list(spec.feature_names)].to_numpy(dtype=np.float32)
        sc_adv_all = 1.0 - _predict_probs_batched(mod, torch.from_numpy(x_adv_m_all), device, eval_bs)[:, benign_idx]

        det_vec = np.zeros(len(df_orig), dtype=bool)
        jt_ev_vec = np.zeros(len(df_orig), dtype=bool)
        for i, k in enumerate(orig_tuples):
            cands = adv_by_key.get(k, [])
            if not cands:
                continue
            if len(cands) > 1:
                det_vec[i] = all(float(sc_adv_all[j_idx]) >= tau for j_idx in cands)
                continue
            j_idx = cands[0]
            sc_a = float(sc_adv_all[j_idx])
            det_vec[i] = sc_a >= tau
            ok = True
            for imm_c in spec.immutable:
                if abs(float(df_adv_m.iloc[j_idx][imm_c]) - float(df_orig.iloc[i][imm_c])) > 1e-2:
                    ok = False
                    break
            if ok:
                for prim_c in ("Total Fwd Packet", "Total Length of Fwd Packet", "Flow Duration"):
                    if float(df_adv_m.iloc[j_idx][prim_c]) + 1e-2 < float(df_orig.iloc[i][prim_c]):
                        ok = False
                        break
            if ok:
                for bwd_c in ("Total Bwd packets", "Total Length of Bwd Packet"):
                    if abs(float(df_adv_m.iloc[j_idx][bwd_c]) - float(df_orig.iloc[i][bwd_c])) > 1e-2:
                        ok = False
                        break
            if ok and sc_a < tau:
                jt_ev_vec[i] = True

        assert int(jt_ev_vec.sum()) == int(cl_adap["models"][m_name]["J_joint_count"]), (
            f"J_joint_count mismatch for {m_name}: {jt_ev_vec.sum()} vs {cl_adap['models'][m_name]['J_joint_count']}"
        )
        det_vectors[m_name] = det_vec
        jt_ev_vectors[m_name] = jt_ev_vec
        print(
            f"[Tier-1 Aligned {m_name:11s}] Det={det_vec.sum()}/381 ({det_vec.mean()*100:.2f}%) | "
            f"J_joint={jt_ev_vec.sum()}/381 ({jt_ev_vec.mean()*100:.2f}%)",
            flush=True,
        )

    aligned_det = {
        f"ProtoGuard_vs_{bm}": _exact_mcnemar_pair(det_vectors["ProtoGuard"], det_vectors[bm], "adversarial_detection_score_ge_tau")
        for bm in ("CPGD-AT", "CPGD-AT+EMA", "TRADES", "Undefended")
    }
    aligned_jt = {
        f"ProtoGuard_vs_{bm}": _exact_mcnemar_pair(jt_ev_vectors["ProtoGuard"], jt_ev_vectors[bm], "joint_realizable_evasion_J_over_T")
        for bm in ("CPGD-AT", "CPGD-AT+EMA", "TRADES", "Undefended")
    }
    t1["mcnemar_381_flows_aligned"] = {
        "protocol": "5-restart adaptive C-PGD (step_scales=[0.01,0.05,0.25,1.0,0.02]) matching adaptive_cpgd_closure",
        "detection_state": aligned_det,
        "joint_realizable_evasion_J_over_T": aligned_jt,
    }
    # Keep legacy field synchronized with aligned detection state for backward compatibility
    t1["mcnemar_381_flows"] = {
        k: {
            "n_paired": v["n_paired"],
            "pg_det_and_base_det_n11": v["both_true_n11"],
            "pg_det_and_base_ev_n10": v["pg_true_base_false_n10"],
            "pg_ev_and_base_det_n01": v["pg_false_base_true_n01"],
            "pg_ev_and_base_ev_n00": v["both_false_n00"],
            "discordant_pairs": v["discordant_pairs"],
            "exact_two_sided_p": v["exact_two_sided_p"],
            "pg_dr": v["pg_rate"],
            "base_dr": v["base_rate"],
            "dr_diff_pg_minus_base": v["diff_pg_minus_base"],
        }
        for k, v in aligned_det.items()
    }

    # 3. Direct Packet-Space BB 100-flow scoring for CPGD-AT+EMA on exact same 100 chosen 5-tuples
    bb_orig_pcap = wdir / "tier1_bb100_orig.pcap"
    rng = np.random.default_rng(2026)
    orig_keys_c = orig_canons
    by_lbl: dict[str, list[tuple[Any, Any]]] = {}
    for ck, lbl in flow_label_map.items():
        if ck in set(orig_keys_c):
            by_lbl.setdefault(lbl, []).append(ck)
    chosen_keys: list[tuple[Any, Any]] = []
    lbls = sorted(by_lbl.keys())
    per_cls = max(1, 100 // max(1, len(lbls)))
    for lbl in lbls:
        pool = by_lbl[lbl]
        idx = rng.choice(len(pool), size=min(len(pool), per_cls), replace=False)
        chosen_keys.extend(pool[int(i)] for i in idx)
    rem = [k for k in orig_keys_c if k not in set(chosen_keys)]
    while len(chosen_keys) < 100 and rem:
        chosen_keys.append(rem.pop(0))
    chosen_set = set(chosen_keys[:100])

    def _pkt_canon(pkt: Any) -> tuple[Any, Any] | None:
        if IP not in pkt:
            return None
        ip = pkt[IP]
        if TCP in pkt:
            l4, proto = pkt[TCP], 6
        elif UDP in pkt:
            l4, proto = pkt[UDP], 17
        else:
            return None
        return canon_pair_from_5tuple(str(ip.src), int(l4.sport), str(ip.dst), int(l4.dport), proto)

    pkts_100 = [p for p in rdpcap(str(orig_pcap)) if _pkt_canon(p) in chosen_set]
    wrpcap(str(bb_orig_pcap), pkts_100)
    df_bb_orig = extract_pcap_to_df(bb_orig_pcap, spec, wdir / "cfm_bb100_orig")
    bb_keys = [canon_pair_from_5tuple(str(r["Src IP"]).strip(), int(r["Src Port"]), str(r["Dst IP"]).strip(), int(r["Dst Port"]), int(r["Protocol"])) for _, r in df_bb_orig.iterrows()]

    def _score_canon_map(df_c: Any, m_obj: Any, tau_v: float) -> dict[tuple[Any, Any], tuple[float, bool]]:
        x_arr = df_c[list(spec.feature_names)].to_numpy(dtype=np.float32)
        with torch.no_grad():
            probs = torch.softmax(m_obj(torch.from_numpy(x_arr).to(device)), dim=-1).cpu().numpy()
        scs = 1.0 - probs[:, benign_idx]
        ks = [canon_pair_from_5tuple(str(r["Src IP"]).strip(), int(r["Src Port"]), str(r["Dst IP"]).strip(), int(r["Dst Port"]), int(r["Protocol"])) for _, r in df_c.iterrows()]
        out_m: dict[tuple[Any, Any], tuple[float, bool]] = {}
        for ck, s_v in zip(ks, scs):
            sf = float(s_v)
            if ck not in out_m or sf < out_m[ck][0]:
                out_m[ck] = (sf, bool(sf >= tau_v))
        return out_m

    orig_map = _score_canon_map(df_bb_orig, ema_mod, ema_tau)
    best_sc_bb = {k: orig_map[k][0] for k in bb_keys}
    best_params_bb = {k: (0.0, 0) for k in bb_keys}
    clean_det_bb = {k: orig_map[k][1] for k in bb_keys}
    trials: list[Any] = [(0.05, 64), (0.25, 256), (0.75, 512), (1.50, 1024), (3.00, 1024), (0.15, 1024), "rand1", "rand2"]
    for t_idx, tr in enumerate(trials):
        tp: dict[tuple[Any, Any], tuple[float, int]] = {}
        for k in bb_keys:
            if best_sc_bb[k] < ema_tau:
                tp[k] = best_params_bb[k]
            elif isinstance(tr, tuple):
                tp[k] = tr
            else:
                tp[k] = (float(rng.uniform(0.02, 2.5)), int(rng.choice([0, 64, 128, 256, 512, 1024, 1400])))
        cp = wdir / f"bb100_cpgd_at_ema_t{t_idx}.pcap"
        rewrite_pcap_fwd_only(bb_orig_pcap, cp, per_flow_params=tp, max_flow_dur_s=115.0, mtu=1500)
        cm = _score_canon_map(extract_pcap_to_df(cp, spec, wdir / f"cfm_bb100_cpgd_at_ema_t{t_idx}"), ema_mod, ema_tau)
        for k in bb_keys:
            if k in cm and cm[k][0] < best_sc_bb[k]:
                best_sc_bb[k] = cm[k][0]
                best_params_bb[k] = tp[k]
    final_bb = wdir / "bb100_cpgd_at_ema_final.pcap"
    rw_bb = rewrite_pcap_fwd_only(bb_orig_pcap, final_bb, per_flow_params=best_params_bb, max_flow_dur_s=115.0, mtu=1500)
    cl_bb = evaluate_tier1_closure(bb_orig_pcap, final_bb, {"CPGD-AT+EMA": ema_mod}, {"CPGD-AT+EMA": ema_tau}, spec, cpu_rep, wdir / "cfm_bb100_cpgd_at_ema_final", benign_idx=benign_idx, flow_label_map=flow_label_map)
    n_cd = sum(1 for k in bb_keys if clean_det_bb[k])
    er_all_bb = float(sum(1 for k in bb_keys if best_sc_bb[k] < ema_tau)) / float(max(1, len(bb_keys)))
    er_cond_bb = float(sum(1 for k in bb_keys if clean_det_bb[k] and best_sc_bb[k] < ema_tau)) / float(max(1, n_cd))
    t1["direct_packet_space_bb_100_flows"]["methods"]["CPGD-AT+EMA"] = {
        "n_flows": len(bb_keys),
        "n_clean_detected": n_cd,
        "ER_all": er_all_bb,
        "ER_conditional": er_cond_bb,
        "DR": 1.0 - er_all_bb,
        "rate_retention_r1_over_r0": float(rw_bb["rate_retention_r1_over_r0"]),
        "fd_dag_pass_rate": float(cl_bb["fd_dag_adv_overall_pass_rate"]),
    }
    t1_p.write_text(json.dumps(t1, indent=2), encoding="utf-8")
    print(f"[Tier-1 BB100 CPGD-AT+EMA] DR={(1-er_all_bb)*100:.2f}% ER_all={er_all_bb*100:.2f}% ER_cond={er_cond_bb*100:.2f}%", flush=True)


def run_tier2_cpgd_ema_replay(device: torch.device) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    split_meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    train_ds = ParquetFlowDataset(PROJECT_ROOT / cfg["dataset"]["parquet_path"], spec.feature_names, indices=splits["train_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])

    ema_mod = _load_model_with_slug("CPGD-AT", PROJECT_ROOT / "results/checkpoints/main_cic2017/cpgd_at_ema_seed42.pt", norm, spec, num_classes, train_cfg, device)
    ema_tau = float(json.loads((PROJECT_ROOT / "results/logs/main_cic2017/cpgd_at_ema_seed42.json").read_text())["tau_0.1pct"])

    t2_p = PROJECT_ROOT / "results" / "logs" / "tier2_testbed_results.json"
    t2 = json.loads(t2_p.read_text(encoding="utf-8"))
    cfm_root = PROJECT_ROOT / "data" / "processed_pcaps" / "tier2_v07_cache" / "tier2" / "cfm_work"

    for atk, ad in t2["attacks"].items():
        base_er = None
        df_b0_all = None
        for b_idx, lv in enumerate(ad["budget_levels"]):
            delay_ms = float(lv["delay_ms"])
            dfs = [
                load_cfm_output_df(cfm_root / f"{atk}_b{b_idx}_{int(delay_ms)}ms_r{r}" / "output", spec)
                for r in range(int(lv["n_batches"]))
            ]
            df_ext = dfs[0] if len(dfs) == 1 else __import__("pandas").concat(dfs, ignore_index=True)
            x_np = df_ext[list(spec.feature_names)].to_numpy(dtype=np.float32)
            with torch.no_grad():
                probs = torch.softmax(ema_mod(torch.from_numpy(x_np).to(device)), dim=-1).cpu().numpy()
            scs = 1.0 - probs[:, benign_idx]
            n_f = int(len(scs))
            det_c = int((scs >= ema_tau).sum())
            ev_c = n_f - det_c
            det_r = float(det_c) / float(max(1, n_f))
            ev_r = 1.0 - det_r
            dr_lo, dr_hi = wilson_ci(det_c, n_f)
            er_lo, er_hi = wilson_ci(ev_c, n_f)
            if b_idx == 0:
                base_er = ev_r
                df_b0_all = x_np
            d_er = ev_r - float(base_er)
            lv["live_model_eval"]["CPGD-AT+EMA"] = {
                "n_flows": n_f,
                "detected_count": det_c,
                "evaded_count": ev_c,
                "detection_rate": det_r,
                "evasion_rate": ev_r,
                "wilson_ci95_dr": [float(dr_lo), float(dr_hi)],
                "wilson_ci95_er": [float(er_lo), float(er_hi)],
                "mean_score": float(np.mean(scs)),
                "baseline_er_0ms": float(base_er),
                "incremental_er_over_0ms": d_er,
                "delta_er_vs_0ms": d_er,
            }
            lv.setdefault("incremental_evasion_vs_0ms", {})["CPGD-AT+EMA"] = d_er

            # Offline frozen f_env proxy comparison
            assert df_b0_all is not None
            b_proxy = max(0.0, delay_ms / 1000.0)
            if b_proxy == 0.0:
                er_off = ev_r
            else:
                bcfg = {k: v * b_proxy for k, v in repair_op.default_budget.items()}
                x_off = DirectionAwareCPGD(
                    ema_mod, repair_op,
                    benign_idx, budget_cfg=bcfg, steps=20, step_size=0.25 * norm.scale.to(device),
                    n_restarts=1, objective="margin", use_feasible_scale=True, seed=42,
                ).attack(torch.from_numpy(df_b0_all).to(device)).cpu()
                with torch.no_grad():
                    p_off = torch.softmax(ema_mod(x_off.to(device)), dim=-1).cpu().numpy()
                er_off = float(((1.0 - p_off[:, benign_idx]) < ema_tau).mean())
            lv["offline_frozen_fenv_evasion_est"]["CPGD-AT+EMA"] = er_off
            lv["live_minus_frozen_fenv_gap"]["CPGD-AT+EMA"] = float(ev_r - er_off)

    t2_p.write_text(json.dumps(t2, indent=2), encoding="utf-8")
    print(f"Replayed CPGD-AT+EMA across all 75 cached Tier-2 PCAPs in {t2_p}", flush=True)


def run_extreme_low_fpr_and_latency(device: torch.device) -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]
    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    tcfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    benign_idx, num_classes = int(meta["benign_label_id"]), int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))
    step_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    cal_b = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    test_y = test_ds.y.numpy()
    b_mask = test_y == benign_idx
    strat_x, strat_y = strat_ds.x, strat_ds.y.numpy()
    caa_x, caa_y, _ = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)

    models_ex = [
        ("HD_Full", "ProtoGuard", "main_cic2017/protoguard_seed{s}.pt"),
        ("HD_Global_LA", "ProtoGuard", "v07_ablations_cic2017/HD_Global_LA_seed{s}.pt"),
        ("CPGD-AT", "CPGD-AT", "main_cic2017/cpgd_at_seed{s}.pt"),
        ("CPGD-AT+EMA", "CPGD-AT", "main_cic2017/cpgd_at_ema_seed{s}.pt"),
    ]
    ex_out: dict[str, Any] = {}
    for vname, arch, pat in models_ex:
        recs_001, recs_0005 = [], []
        s42_ci = {}
        for s in (42, 43, 44):
            mod = _load_model_with_slug(arch, PROJECT_ROOT / "results/checkpoints" / pat.format(s=s), norm, spec, num_classes, tcfg, device)
            cal_sc = 1.0 - _predict_probs_batched(mod, cal_b, device, eval_bs)[:, benign_idx]
            test_probs = _predict_probs_batched(mod, test_ds.x, device, eval_bs)
            test_sc = 1.0 - test_probs[:, benign_idx]
            clean_caa = 1.0 - _predict_probs_batched(mod, caa_x, device, eval_bs)[:, benign_idx]
            best_cpgd = np.full(len(caa_y), np.inf, dtype=np.float64)
            for r_idx, (ri, ss) in enumerate([(True, 0.01), (True, 0.05), (True, 0.25), (False, 0.02)]):
                adv = DirectionAwareCPGD(mod, repair_op, benign_idx, steps=40, step_size=step_vec, n_restarts=1, objective="margin", random_init=ri, use_feasible_scale=True, projected_grad=False, step_scale=ss, seed=s + r_idx).attack(caa_x.to(device)).cpu()
                best_cpgd = np.minimum(best_cpgd, 1.0 - _predict_probs_batched(mod, adv, device, eval_bs)[:, benign_idx])

            for tgt_fpr, holder, tag in ((0.0001, recs_001, "fpr_0.01pct"), (0.00005, recs_0005, "fpr_0.005pct")):
                tau, _, _ = calibrate_threshold(cal_sc, target_fpr=tgt_fpr)
                fp_cnt = int((test_sc[b_mask] >= tau).sum())
                n_b = int(b_mask.sum())
                mr = compute_minority_recall(test_y, test_probs, tau=tau, benign_idx=benign_idx, minority_classes=minority_classes)
                em = compute_evasion_metrics(caa_y, clean_caa, best_cpgd, tau=tau, benign_idx=benign_idx)
                holder.append({
                    "test_fpr": float(fp_cnt) / float(n_b),
                    "DR_clean": float((test_sc[~b_mask] >= tau).mean()),
                    "minority_alert_recall": float(mr["minority_alert_recall"]),
                    "minority_fine_recall": float(mr["minority_fine_recall"]),
                    "cpgd_er_all": float(em["ER_all"]),
                    "cpgd_er_cond": float(em["ER_conditional"]),
                })
                if s == 42:
                    s42_ci[tag] = {"test_fp": fp_cnt, "test_nb": n_b, "exact_binomial_ci95": exact_binomial_ci(fp_cnt, n_b, 0.95)}
        ex_out[vname] = {
            "fpr_0.01pct": {k: _mean_std([r[k] for r in recs_001]) for k in recs_001[0]},
            "fpr_0.005pct": {k: _mean_std([r[k] for r in recs_0005]) for k in recs_0005[0]},
            "seed42_count_and_ci95": s42_ci,
        }
        print(
            f"[Extreme Low-FPR {vname:11s}] 0.01% MinA={ex_out[vname]['fpr_0.01pct']['minority_alert_recall']['mean']*100:.2f}% "
            f"CPGD_ER={ex_out[vname]['fpr_0.01pct']['cpgd_er_all']['mean']*100:.2f}% | "
            f"0.005% MinA={ex_out[vname]['fpr_0.005pct']['minority_alert_recall']['mean']*100:.2f}%",
            flush=True,
        )

    ex_p = PROJECT_ROOT / "results" / "logs" / "v08_hdcat_extreme_low_fpr.json"
    ex_p.write_text(json.dumps({"dataset": "cic2017", "seeds": [42, 43, 44], "variants": ex_out}, indent=2), encoding="utf-8")

    # Add CPGD-AT+EMA to latency_overhead_cic2017.json
    lat_p = PROJECT_ROOT / "results" / "logs" / "latency_overhead_cic2017.json"
    lat = json.loads(lat_p.read_text(encoding="utf-8"))
    main17 = json.loads((PROJECT_ROOT / "results" / "logs" / "main_cic2017_summary.json").read_text(encoding="utf-8"))
    cfm_ms = float((lat.get("cicflowmeter_extraction_overhead") or {}).get("ms_per_flow", 0.0))
    mod_ema_cpu = _load_model_with_slug("CPGD-AT", PROJECT_ROOT / "results/checkpoints/main_cic2017/cpgd_at_ema_seed42.pt", norm, spec, num_classes, tcfg, torch.device("cpu"))
    cpu_lat = benchmark_cpu_single_flow(mod_ema_cpu, test_ds.x[0].numpy(), n_warmup=200, n_iters=2000)
    cpu_batch = benchmark_cpu_batch_throughput(mod_ema_cpu, test_ds.x[:256], n_threads=8, n_warmup=20, n_iters=100)
    gpu_lat = benchmark_gpu_batch_throughput(mod_ema_cpu, test_ds.x[:256], device=device, n_warmup=50, n_iters=500)
    lat["models"]["CPGD-AT+EMA"] = {
        "model_size": count_model_size(mod_ema_cpu),
        "train_seconds": float(main17["methods"]["CPGD-AT+EMA"]["train_seconds_mean"]),
        "cpu_single_flow_omp1": cpu_lat,
        "cpu_batch_256_8threads": cpu_batch,
        "batch_256_throughput": gpu_lat,
        "end_to_end_ms_per_flow_with_cfm": float(cpu_lat["median_ms"] + cfm_ms),
    }
    lat_p.write_text(json.dumps(lat, indent=2), encoding="utf-8")
    print(f"Saved extreme low-FPR ({ex_p}) and updated latency ({lat_p})", flush=True)


def main() -> int:
    device = configure_runtime(max_threads=8)
    run_unsw_matched_fpr_curves(device)
    run_tier1_aligned_and_cpgd_ema(device)
    run_tier2_cpgd_ema_replay(device)
    run_extreme_low_fpr_and_latency(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
