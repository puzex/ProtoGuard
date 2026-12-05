"""Stage 2 (v0.6): Tier-1 381-flow exact McNemar test + 100-flow Direct Packet-Space Black-Box Search."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scapy.all import IP, TCP, UDP, rdpcap, wrpcap
from scipy.stats import binomtest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_problem_space_and_cost import _load_frozen_models
from src.attacks.c_pgd import DirectionAwareCPGD
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.models.norm import FixedAffineNorm
from src.problem_space.cfm_wrapper import extract_pcap_to_df
from src.problem_space.tier1_scapy import (
    canon_pair_from_5tuple,
    evaluate_tier1_closure,
    rewrite_pcap_fwd_only,
)
from src.utils import configure_runtime

MODELS_TIER1 = ["Undefended", "TRADES", "CPGD-AT", "ProtoGuard"]
SLUG_MAP = {
    "Undefended": "undefended",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "ProtoGuard": "protoguard",
}


def _pkt_canon(pkt: Any) -> tuple[Any, Any] | None:
    if IP not in pkt:
        return None
    ip = pkt[IP]
    if TCP in pkt:
        l4 = pkt[TCP]
        proto = 6
    elif UDP in pkt:
        l4 = pkt[UDP]
        proto = 17
    else:
        return None
    return canon_pair_from_5tuple(str(ip.src), int(l4.sport), str(ip.dst), int(l4.dport), proto)


def _df_canon_keys(df: Any) -> list[tuple[Any, Any]]:
    return [
        canon_pair_from_5tuple(
            str(r["Src IP"]).strip(),
            int(r["Src Port"]),
            str(r["Dst IP"]).strip(),
            int(r["Dst Port"]),
            int(r["Protocol"]),
        )
        for _, r in df.iterrows()
    ]


def _score_by_canon(df: Any, mod: Any, tau: float, spec: Any, benign_idx: int, device: torch.device) -> dict[tuple[Any, Any], tuple[float, bool]]:
    x_np = df[list(spec.feature_names)].to_numpy(dtype=np.float32)
    with torch.no_grad():
        probs = torch.softmax(mod(torch.from_numpy(x_np).to(device)), dim=-1).cpu().numpy()
    scores = 1.0 - probs[:, benign_idx]
    keys = _df_canon_keys(df)
    out: dict[tuple[Any, Any], tuple[float, bool]] = {}
    for k, sc in zip(keys, scores):
        sc_f = float(sc)
        if k not in out or sc_f < out[k][0]:
            out[k] = (sc_f, bool(sc_f >= tau))
    return out


def _exact_mcnemar(pg_det: np.ndarray, base_det: np.ndarray) -> dict[str, Any]:
    n11 = int(np.sum(pg_det & base_det))
    n10 = int(np.sum(pg_det & (~base_det)))
    n01 = int(np.sum((~pg_det) & base_det))
    n00 = int(np.sum((~pg_det) & (~base_det)))
    discordant = n10 + n01
    pval = float(binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue) if discordant > 0 else 1.0
    return {
        "n_paired": int(len(pg_det)),
        "pg_det_and_base_det_n11": n11,
        "pg_det_and_base_ev_n10": n10,
        "pg_ev_and_base_det_n01": n01,
        "pg_ev_and_base_ev_n00": n00,
        "discordant_pairs": discordant,
        "exact_two_sided_p": pval,
        "pg_dr": float(pg_det.mean()),
        "base_dr": float(base_det.mean()),
        "dr_diff_pg_minus_base": float(pg_det.mean() - base_det.mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 v0.6: Tier-1 McNemar (381 flows) & Direct Packet-Space BB (100 flows).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", default="/tmp/protoguard_v06_tier1_ps")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    device = configure_runtime(max_threads=int(cfg.get("runtime", {}).get("max_threads", 8)))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    split_meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    parquet_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]
    train_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["train_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])

    models, taus = _load_frozen_models(MODELS_TIER1, args.seed, norm, spec, num_classes, train_cfg, device)

    tier1_dir = PROJECT_ROOT / "data" / "processed_pcaps" / "cic2017_tier1"
    orig_pcap = tier1_dir / "cic2017_tier1_test_mal_combined.pcap"
    manifest = json.loads((tier1_dir / "manifest.json").read_text(encoding="utf-8"))
    flow_label_map = {
        canon_pair_from_5tuple(r["src_ip"], r["src_port"], r["dst_ip"], r["dst_port"], 6): str(r["label"])
        for r in manifest["flows"]
    }

    wdir = Path(args.work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    df_orig = extract_pcap_to_df(orig_pcap, spec, wdir / "cfm_orig")
    x_orig_np = df_orig[list(spec.feature_names)].to_numpy(dtype=np.float32)
    x_orig_dev = torch.from_numpy(x_orig_np).to(device)
    orig_keys = _df_canon_keys(df_orig)

    i_dur = spec.index("Flow Duration")
    i_sfwd = spec.index("Total Length of Fwd Packet")
    i_nfwd = spec.index("Total Fwd Packet")
    i_act_data = spec.index("Fwd Act Data Pkts")
    step_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    # 1) Exact McNemar on 381-flow Adaptive C-PGD -> Scapy PCAP closure
    det_vectors_381: dict[str, np.ndarray] = {}
    for m_name in MODELS_TIER1:
        mod = models[m_name]
        tau = taus[m_name]
        best_adv_np = x_orig_np.copy()
        best_sc = np.full(len(df_orig), np.inf, dtype=np.float64)
        for r_idx, (r_init, s_scale) in enumerate([(True, 0.05), (True, 0.25), (True, 1.0), (False, 0.1)]):
            cpgd = DirectionAwareCPGD(
                model=mod, repair_op=repair_op, benign_idx=benign_idx, steps=40, step_size=step_vec,
                n_restarts=1, objective="margin", random_init=r_init, use_feasible_scale=True,
                projected_grad=False, step_scale=s_scale, seed=args.seed + r_idx,
            )
            cand = cpgd.attack(x_orig_dev).cpu().numpy()
            with torch.no_grad():
                sc = 1.0 - torch.softmax(mod(torch.from_numpy(cand).to(device)), dim=-1)[:, benign_idx].cpu().numpy()
            better = sc < best_sc
            best_sc = np.where(better, sc, best_sc)
            best_adv_np[better] = cand[better]

        per_flow_params: dict[tuple[Any, Any], tuple[float, int]] = {}
        for i, ck in enumerate(orig_keys):
            n_fwd = max(1, int(round(float(x_orig_np[i, i_nfwd]))))
            n_data = max(1, int(round(float(x_orig_np[i, i_act_data]))))
            d_dur_s = max(0.0, float(best_adv_np[i, i_dur] - x_orig_np[i, i_dur]) / 1e6)
            d_bytes = max(0.0, float(best_adv_np[i, i_sfwd] - x_orig_np[i, i_sfwd]))
            per_flow_params[ck] = (d_dur_s / float(max(1, n_fwd - 1)) if n_fwd >= 2 else 0.0, int(round(d_bytes / float(n_data))))

        adv_pcap = wdir / f"tier1_adap_{SLUG_MAP[m_name]}.pcap"
        rewrite_pcap_fwd_only(orig_pcap, adv_pcap, per_flow_params=per_flow_params, max_flow_dur_s=115.0, mtu=1500)
        df_adv = extract_pcap_to_df(adv_pcap, spec, wdir / f"cfm_adap_{SLUG_MAP[m_name]}")
        sc_map = _score_by_canon(df_adv, mod, tau, spec, benign_idx, device)
        det_vec = np.array([sc_map[k][1] if k in sc_map else False for k in orig_keys], dtype=bool)
        det_vectors_381[m_name] = det_vec
        print(f"[Tier-1 381-flow McNemar prep {m_name:10s}] DR={det_vec.mean()*100:.2f}% ({det_vec.sum()}/{len(det_vec)})", flush=True)

    mcnemar_res = {
        f"ProtoGuard_vs_{base_m}": _exact_mcnemar(det_vectors_381["ProtoGuard"], det_vectors_381[base_m])
        for base_m in ("CPGD-AT", "TRADES", "Undefended")
    }
    for k, v in mcnemar_res.items():
        print(f"[McNemar 381 {k:26s}] n10={v['pg_det_and_base_ev_n10']} n01={v['pg_ev_and_base_det_n01']} p={v['exact_two_sided_p']:.4g}", flush=True)

    # 2) 100-flow Direct Packet-Space Adaptive Black-Box Search (NO feature-space proxy)
    rng = np.random.default_rng(2026)
    by_lbl: dict[str, list[tuple[Any, Any]]] = {}
    for ck, lbl in flow_label_map.items():
        if ck in set(orig_keys):
            by_lbl.setdefault(lbl, []).append(ck)
    chosen_keys: list[tuple[Any, Any]] = []
    lbls = sorted(by_lbl.keys())
    per_cls = max(1, 100 // max(1, len(lbls)))
    for lbl in lbls:
        pool = by_lbl[lbl]
        take = min(len(pool), per_cls)
        idx = rng.choice(len(pool), size=take, replace=False)
        chosen_keys.extend(pool[int(i)] for i in idx)
    # Top up to exactly 100 if needed
    remaining = [k for k in orig_keys if k not in set(chosen_keys)]
    while len(chosen_keys) < 100 and remaining:
        chosen_keys.append(remaining.pop(0))
    chosen_set = set(chosen_keys[:100])

    pkts_all = rdpcap(str(orig_pcap))
    pkts_100 = [p for p in pkts_all if _pkt_canon(p) in chosen_set]
    bb100_orig_pcap = wdir / "tier1_bb100_orig.pcap"
    wrpcap(str(bb100_orig_pcap), pkts_100)
    df_bb_orig = extract_pcap_to_df(bb100_orig_pcap, spec, wdir / "cfm_bb100_orig")
    bb_keys = _df_canon_keys(df_bb_orig)
    print(f"[Direct Packet-Space BB] Sampled {len(bb_keys)} extracted flows from {len(chosen_set)} target 5-tuples", flush=True)

    candidate_schedule = [
        (0.05, 64),
        (0.25, 256),
        (0.75, 512),
        (1.50, 1024),
        (3.00, 1024),
        (0.15, 1024),
    ]

    bb_results: dict[str, Any] = {}
    for m_name in MODELS_TIER1:
        mod = models[m_name]
        tau = taus[m_name]
        orig_map = _score_by_canon(df_bb_orig, mod, tau, spec, benign_idx, device)
        best_sc = {k: orig_map[k][0] for k in bb_keys}
        best_params = {k: (0.0, 0) for k in bb_keys}
        clean_det = {k: orig_map[k][1] for k in bb_keys}

        # 6 global schedule rounds + 2 local random refinement rounds on still-detected flows
        trials = list(candidate_schedule) + ["rand1", "rand2"]
        for t_idx, trial in enumerate(trials):
            trial_params: dict[tuple[Any, Any], tuple[float, int]] = {}
            for k in bb_keys:
                if best_sc[k] < tau:
                    trial_params[k] = best_params[k]
                elif isinstance(trial, tuple):
                    trial_params[k] = trial
                else:
                    d_r = float(rng.uniform(0.02, 2.5))
                    p_r = int(rng.choice([0, 64, 128, 256, 512, 1024, 1400]))
                    trial_params[k] = (d_r, p_r)

            cand_pcap = wdir / f"bb100_{SLUG_MAP[m_name]}_t{t_idx}.pcap"
            rewrite_pcap_fwd_only(bb100_orig_pcap, cand_pcap, per_flow_params=trial_params, max_flow_dur_s=115.0, mtu=1500)
            df_c = extract_pcap_to_df(cand_pcap, spec, wdir / f"cfm_bb100_{SLUG_MAP[m_name]}_t{t_idx}")
            c_map = _score_by_canon(df_c, mod, tau, spec, benign_idx, device)
            for k in bb_keys:
                if k in c_map and c_map[k][0] < best_sc[k]:
                    best_sc[k] = c_map[k][0]
                    best_params[k] = trial_params[k]

        final_pcap = wdir / f"bb100_{SLUG_MAP[m_name]}_final.pcap"
        rw_bb = rewrite_pcap_fwd_only(bb100_orig_pcap, final_pcap, per_flow_params=best_params, max_flow_dur_s=115.0, mtu=1500)
        cl_bb = evaluate_tier1_closure(
            orig_pcap=bb100_orig_pcap,
            adv_pcap=final_pcap,
            models={m_name: mod},
            taus={m_name: tau},
            spec=spec,
            repair_op=cpu_rep,
            work_dir=wdir / f"cfm_bb100_{SLUG_MAP[m_name]}_final",
            benign_idx=benign_idx,
            flow_label_map=flow_label_map,
        )
        n_clean_det = sum(1 for k in bb_keys if clean_det[k])
        n_adv_ev_all = sum(1 for k in bb_keys if best_sc[k] < tau)
        n_adv_ev_cond = sum(1 for k in bb_keys if clean_det[k] and best_sc[k] < tau)
        er_all = float(n_adv_ev_all) / float(max(1, len(bb_keys)))
        er_cond = float(n_adv_ev_cond) / float(max(1, n_clean_det))
        bb_results[m_name] = {
            "n_flows": len(bb_keys),
            "n_clean_detected": n_clean_det,
            "ER_all": er_all,
            "ER_conditional": er_cond,
            "DR": 1.0 - er_all,
            "rate_retention_r1_over_r0": float(rw_bb["rate_retention_r1_over_r0"]),
            "fd_dag_pass_rate": float(cl_bb["fd_dag_adv_overall_pass_rate"]),
        }
        print(
            f"[Direct Packet-Space BB {m_name:10s}] DR={(1-er_all)*100:.2f}% | ER_all={er_all*100:.2f}% (cond={er_cond*100:.2f}%) | "
            f"r1/r0={rw_bb['rate_retention_r1_over_r0']:.4f} | FD_DAG={bb_results[m_name]['fd_dag_pass_rate']:.4f}",
            flush=True,
        )

    tier1_out = PROJECT_ROOT / "results" / "logs" / "tier1_pcap_closure.json"
    payload = json.loads(tier1_out.read_text(encoding="utf-8")) if tier1_out.exists() else {}
    payload["mcnemar_381_flows"] = mcnemar_res
    payload["direct_packet_space_bb_100_flows"] = {
        "n_target_flows": 100,
        "n_extracted_flows": len(bb_keys),
        "n_search_rounds": 8,
        "methods": bb_results,
    }
    tier1_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Updated {tier1_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
