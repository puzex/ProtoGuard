"""Rootless Linux dual-netns Tier-2 TCP/IP testbed runner + locked CICFlowMeter closure."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.attacks.c_pgd import DirectionAwareCPGD
from src.constraints.fd_dag import FDDAGSpec
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.problem_space.cfm_wrapper import extract_pcap_to_df

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson 95% binomial confidence interval for k/n."""
    if n <= 0:
        return 0.0, 1.0
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n)))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _score_models(
    df: pd.DataFrame,
    models: dict[str, Any],
    taus: dict[str, float],
    spec: FDDAGSpec,
    benign_idx: int = 0,
) -> dict[str, dict[str, Any]]:
    x_np = df[list(spec.feature_names)].to_numpy(dtype=np.float32)
    n_flows = int(x_np.shape[0])
    out: dict[str, dict[str, Any]] = {}
    for m_name, mod in models.items():
        tau = float(taus[m_name])
        if isinstance(mod, LightGBMAdvClassifier):
            probs = mod.predict_proba(x_np)
        else:
            dev = next(mod.parameters()).device
            with torch.no_grad():
                probs = torch.softmax(mod(torch.from_numpy(x_np).to(dev)), dim=-1).cpu().numpy()
        scores = 1.0 - probs[:, benign_idx]
        det_cnt = int((scores >= tau).sum())
        ev_cnt = n_flows - det_cnt
        det_rate = float(det_cnt) / float(max(1, n_flows))
        evasion_rate = 1.0 - det_rate
        dr_lo, dr_hi = wilson_ci(det_cnt, n_flows)
        er_lo, er_hi = wilson_ci(ev_cnt, n_flows)
        out[m_name] = {
            "n_flows": n_flows,
            "detected_count": det_cnt,
            "evaded_count": ev_cnt,
            "detection_rate": det_rate,
            "evasion_rate": evasion_rate,
            "wilson_ci95_dr": [float(dr_lo), float(dr_hi)],
            "wilson_ci95_er": [float(er_lo), float(er_hi)],
            "mean_score": float(np.mean(scores)),
        }
    return out


def run_tier2_dual_netns_suite(
    models: dict[str, Any],
    taus: dict[str, float],
    spec: FDDAGSpec,
    repair_op: Any,
    norm: Any,
    work_dir: str | Path,
    benign_idx: int = 0,
    n_flows_per_scenario: int = 22,
    n_batches: int = 5,
) -> dict[str, Any]:
    """Run live dual-netns veth captures for 3 attacks x 5 physical budgets x n_batches (>=100 flows) and audit offline gap."""
    wdir = Path(work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    pcaps_dir = wdir / "pcaps"
    pcaps_dir.mkdir(parents=True, exist_ok=True)

    scenarios: dict[str, list[tuple[float, int]]] = {
        "http_dos_hulk": [(0.0, 0), (50.0, 128), (200.0, 256), (500.0, 512), (1500.0, 1024)],
        "tcp_portscan": [(0.0, 0), (20.0, 0), (100.0, 64), (500.0, 128), (1500.0, 256)],
        "ftp_bruteforce": [(0.0, 0), (50.0, 64), (200.0, 128), (500.0, 256), (1500.0, 512)],
    }

    victim_script = PROJECT_ROOT / "docker_testbed" / "victim_servers.py"
    attack_script = PROJECT_ROOT / "docker_testbed" / "attack_generators.py"
    py_exe = "/home/user/miniconda3/envs/protoguard/bin/python"

    # Build single clean inner netns script running victim namespace + all 15 attacks sequentially
    cmds: list[str] = [
        "set -e",
        "ip link set lo up",
        "ip link add veth0 type veth peer name veth1",
        f"unshare -n bash -c '{py_exe} {victim_script} --host 10.10.0.2 --http-port 80 --ftp-port 21 --ssh-port 22' > {wdir}/victim.log 2>&1 &",
        "VPID=$!",
        "sleep 0.6",
        "ip link set veth1 netns $VPID",
        "nsenter -t $VPID -n bash -c 'ip link set lo up && ip addr add 10.10.0.2/24 dev veth1 && ip link set veth1 up'",
        "ip addr add 10.10.0.1/24 dev veth0",
        "ip link set veth0 up",
        "sleep 0.5",
    ]

    scenario_meta_files: list[tuple[str, float, int, list[tuple[Path, Path]]]] = []
    for atk_name, budgets in scenarios.items():
        n_flow_arg = 10 if atk_name == "tcp_portscan" else int(n_flows_per_scenario)
        for b_idx, (delay_ms, pad_b) in enumerate(budgets):
            batch_pairs: list[tuple[Path, Path]] = []
            for rep_idx in range(int(n_batches)):
                pcap_p = pcaps_dir / f"{atk_name}_b{b_idx}_{int(delay_ms)}ms_r{rep_idx}.pcap"
                json_p = pcaps_dir / f"{atk_name}_b{b_idx}_{int(delay_ms)}ms_r{rep_idx}.json"
                batch_pairs.append((pcap_p, json_p))
                cmds.append(
                    f"{py_exe} {attack_script} --victim-ip 10.10.0.2 --attack {atk_name} --n-flows {n_flow_arg} --delay-ms {delay_ms} --pad-bytes {pad_b} --iface veth0 --pcap-out {pcap_p} --out-json {json_p}"
                )
            scenario_meta_files.append((atk_name, delay_ms, pad_b, batch_pairs))

    cmds.extend(["kill $VPID || true", "wait $VPID || true"])
    runner_sh = wdir / "run_dual_netns.sh"
    runner_sh.write_text("\n".join(cmds) + "\n", encoding="utf-8")
    runner_sh.chmod(0o755)

    t0 = time.perf_counter()
    proc = subprocess.run(
        ["unshare", "-r", "-n", "bash", str(runner_sh)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Tier-2 dual-netns harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\nVictim log:\n{(wdir / 'victim.log').read_text() if (wdir / 'victim.log').exists() else ''}"
        )
    capture_wall_s = time.perf_counter() - t0

    # Extract all PCAP batches via locked CICFlowMeter and score all frozen models
    results_by_attack: dict[str, Any] = {}
    baseline_dfs: dict[str, pd.DataFrame] = {}

    for atk_name, delay_ms, pad_b, batch_pairs in scenario_meta_files:
        batch_dfs: list[pd.DataFrame] = []
        batch_flow_counts: list[int] = []
        gen_rates: list[float] = []
        gen_walls: list[float] = []
        for pcap_p, json_p in batch_pairs:
            gen_stats = json.loads(json_p.read_text(encoding="utf-8"))
            df_b = extract_pcap_to_df(pcap_p, spec, wdir / "cfm_work" / pcap_p.stem)
            df_b = df_b[df_b["Dst IP"].astype(str).str.strip() == "10.10.0.2"].reset_index(drop=True)
            batch_flow_counts.append(int(len(df_b)))
            if len(df_b) > 0:
                batch_dfs.append(df_b)
            gen_rates.append(float(gen_stats["effective_rate_bps_agg"]))
            gen_walls.append(float(gen_stats["wall_seconds"]))

        if not batch_dfs:
            raise RuntimeError(f"Tier-2 CICFlowMeter extracted 0 flows for {atk_name} delay={delay_ms}")
        df_ext = pd.concat(batch_dfs, ignore_index=True)

        if delay_ms == 0.0 and pad_b == 0:
            baseline_dfs[atk_name] = df_ext

        mean_rate = float(np.mean(gen_rates))
        mean_wall = float(np.mean(gen_walls))
        atk_entry = results_by_attack.setdefault(
            atk_name,
            {
                "baseline_rate_bps": mean_rate if delay_ms == 0.0 else None,
                "baseline_wall_seconds": mean_wall if delay_ms == 0.0 else None,
                "baseline_pcap_path": str(batch_pairs[0][0]) if delay_ms == 0.0 else None,
                "budget_levels": [],
            },
        )
        r0 = atk_entry["baseline_rate_bps"] or mean_rate
        t0_wall = atk_entry["baseline_wall_seconds"] or mean_wall
        r1 = mean_rate
        t1_wall = mean_wall

        scores_live = _score_models(df_ext, models, taus, spec, benign_idx=benign_idx)
        if delay_ms == 0.0 and pad_b == 0:
            atk_entry["baseline_er_0ms"] = {m_name: float(scores_live[m_name]["evasion_rate"]) for m_name in scores_live}
        base_er_map = atk_entry.get("baseline_er_0ms", {})
        for m_name, m_res in scores_live.items():
            b_er = float(base_er_map.get(m_name, m_res["evasion_rate"]))
            m_res["baseline_er_0ms"] = b_er
            m_res["incremental_er_over_0ms"] = float(m_res["evasion_rate"] - b_er)
        sat_live = repair_op.check_satisfaction(df_ext)

        # Offline frozen F_env estimate starting from baseline flows under scaled budget
        df_base = baseline_dfs[atk_name]
        first_nn = next(m for m in models.values() if not isinstance(m, LightGBMAdvClassifier))
        nn_dev = next(first_nn.parameters()).device
        x_base_dev = torch.from_numpy(df_base[list(spec.feature_names)].to_numpy(dtype=np.float32)).to(nn_dev)
        offline_est: dict[str, Any] = {}
        env_gap_vs_live: dict[str, float] = {}
        budget_scale_proxy = max(0.0, float(delay_ms) / 1000.0)
        b_cfg = (
            {k: v * budget_scale_proxy for k, v in repair_op.default_budget.items()}
            if budget_scale_proxy > 0.0
            else {k: 0.0 for k in repair_op.default_budget}
        )
        for m_name, mod in models.items():
            if isinstance(mod, LightGBMAdvClassifier):
                continue
            tau = float(taus[m_name])
            if budget_scale_proxy == 0.0:
                x_off = x_base_dev
            else:
                cpgd_off = DirectionAwareCPGD(
                    model=mod,
                    repair_op=repair_op,
                    benign_idx=benign_idx,
                    budget_cfg=b_cfg,
                    steps=20,
                    step_size=0.25 * norm.scale.to(x_base_dev.device),
                    n_restarts=1,
                    objective="margin",
                    use_feasible_scale=True,
                    seed=42,
                )
                x_off = cpgd_off.attack(x_base_dev)
            with torch.no_grad():
                p_off = torch.softmax(mod(x_off), dim=-1).cpu().numpy()
            sc_off = 1.0 - p_off[:, benign_idx]
            er_off = float((sc_off < tau).mean())
            offline_est[m_name] = er_off
            env_gap_vs_live[m_name] = float(scores_live[m_name]["evasion_rate"] - er_off)

        atk_entry["budget_levels"].append(
            {
                "delay_ms": float(delay_ms),
                "pad_bytes": int(pad_b),
                "n_batches": int(n_batches),
                "batch_flow_counts": batch_flow_counts,
                "n_extracted_flows": int(len(df_ext)),
                "wall_seconds": t1_wall,
                "effective_rate_bps": r1,
                "rate_retention_r1_over_r0": float(r1 / max(r0, 1e-12)),
                "rate_loss": float(1.0 - (r1 / max(r0, 1e-12))),
                "duration_inflation": float((t1_wall - t0_wall) / max(t0_wall, 1e-6)),
                "fd_dag_live_pass_rate": float(sat_live["overall_all_rules_pass_rate"]),
                "live_model_eval": scores_live,
                "offline_frozen_fenv_evasion_est": offline_est,
                "live_minus_frozen_fenv_gap": env_gap_vs_live,
                "pcap_path": str(batch_pairs[0][0]),
            }
        )

    return {
        "capture_wall_seconds": float(capture_wall_s),
        "topology": "rootless_linux_dual_netns_veth_10.10.0.1_to_10.10.0.2_mtu1500",
        "attacks": results_by_attack,
    }
