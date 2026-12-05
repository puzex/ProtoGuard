"""RQ1 Threat Realism audit (Table 3): Unconstrained PGD vs Symmetric Constrained vs FD-DAG v4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import _predict_probs_batched
from src.attacks.c_pgd import DirectionAwareCPGD
from src.constraints.fd_dag import FDDAGSpec, load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import calibrate_threshold
from src.eval.metrics import compute_evasion_metrics
from src.losses.ac_trades import compute_u_margin
from src.models.backbones import ResNet1D
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed

METHODS = ["Undefended", "TRADES", "CPGD-AT", "ProtoGuard"]
SLUG_MAP = {
    "Undefended": "undefended",
    "TRADES": "trades",
    "CPGD-AT": "cpgd_at",
    "ProtoGuard": "protoguard",
}


def _unconstrained_pgd_attack(
    model: nn.Module,
    x_phys: torch.Tensor,
    eps_phys_mat: torch.Tensor,
    benign_idx: int,
    steps: int = 100,
    n_restarts: int = 10,
    warm_start: torch.Tensor | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Multi-restart unconstrained PGD-Linf strictly containing eps_phys_mat and optional warm_start."""
    set_global_seed(seed)
    x_orig = x_phys.detach()
    step_phys = (2.5 / float(max(1, steps))) * eps_phys_mat

    was_training = model.training
    saved_req = [p.requires_grad for p in model.parameters()]
    best_x = warm_start.detach().clone() if warm_start is not None else x_orig.clone()
    with torch.no_grad():
        best_u = compute_u_margin(model(best_x), benign_idx=benign_idx)

    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        for r in range(max(1, int(n_restarts))):
            if r == 0 and warm_start is not None:
                delta = torch.clamp(warm_start.detach() - x_orig, min=-eps_phys_mat, max=eps_phys_mat)
            else:
                delta = (torch.rand_like(x_orig) * 2.0 - 1.0) * eps_phys_mat
            for _ in range(steps):
                delta.requires_grad_(True)
                u = compute_u_margin(model(x_orig + delta), benign_idx=benign_idx)
                grad = torch.autograd.grad(u.sum(), delta, only_inputs=True)[0]
                with torch.no_grad():
                    delta = delta.detach() + step_phys * grad.sign()
                    delta = torch.minimum(torch.maximum(delta, -eps_phys_mat), eps_phys_mat)
            with torch.no_grad():
                cand = x_orig + delta.detach()
                u_cand = compute_u_margin(model(cand), benign_idx=benign_idx)
                imp = u_cand > best_u
                if imp.any():
                    best_x[imp] = cand[imp]
                    best_u[imp] = u_cand[imp]
        return best_x.detach()
    finally:
        for p, req in zip(model.parameters(), saved_req):
            p.requires_grad_(req)
        model.train(was_training)


def _symmetric_constrained_pgd_attack(
    model: nn.Module,
    x_phys: torch.Tensor,
    eps_phys_mat: torch.Tensor,
    spec: FDDAGSpec,
    benign_idx: int,
    steps: int = 100,
    n_restarts: int = 10,
    warm_start: torch.Tensor | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Symmetric bidirectional L_inf PGD with only basic immutability/non-negativity/int rounding."""
    set_global_seed(seed)
    x_orig = x_phys.detach()
    device = x_orig.device
    step_phys = (2.5 / float(max(1, steps))) * eps_phys_mat

    mut_mask = torch.ones((1, x_orig.shape[1]), device=device, dtype=torch.float32)
    mut_mask[0, spec.indices(spec.immutable)] = 0.0

    nonneg_cols = set(spec.feature_names) - {"Flow Bytes/s", "Flow Packets/s"} - set(spec.immutable)
    lb_mask = torch.zeros((1, x_orig.shape[1]), device=device, dtype=torch.bool)
    for idx, name in enumerate(spec.feature_names):
        if name in nonneg_cols:
            lb_mask[0, idx] = True
    imm_set = set(spec.indices(spec.immutable))
    int_idx = [i for i in spec.indices(spec.integer_features) if i not in imm_set]

    def _project(cand: torch.Tensor) -> torch.Tensor:
        delta = torch.clamp(cand - x_orig, min=-eps_phys_mat, max=eps_phys_mat) * mut_mask
        x_p = x_orig + delta
        x_p = torch.where(lb_mask, torch.clamp(x_p, min=0.0), x_p)
        if int_idx:
            x_clone = x_p.clone()
            x_clone[:, int_idx] = torch.round(x_clone[:, int_idx])
            x_p = x_clone
        return x_p

    was_training = model.training
    saved_req = [p.requires_grad for p in model.parameters()]
    best_x = _project(warm_start.detach()) if warm_start is not None else x_orig.clone()
    with torch.no_grad():
        best_u = compute_u_margin(model(best_x), benign_idx=benign_idx)

    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        for r in range(max(1, int(n_restarts))):
            if r == 0 and warm_start is not None:
                x_adv = _project(warm_start.detach())
            else:
                x_adv = _project(x_orig + (torch.rand_like(x_orig) * 2.0 - 1.0) * eps_phys_mat)
            for _ in range(steps):
                x_in = x_adv.detach().requires_grad_(True)
                u = compute_u_margin(model(x_in), benign_idx=benign_idx)
                grad = torch.autograd.grad(u.sum(), x_in, only_inputs=True)[0]
                with torch.no_grad():
                    x_adv = _project(x_in.detach() + step_phys * grad.sign())
            with torch.no_grad():
                u_cand = compute_u_margin(model(x_adv), benign_idx=benign_idx)
                imp = u_cand > best_u
                if imp.any():
                    best_x[imp] = x_adv[imp]
                    best_u[imp] = u_cand[imp]
        return best_x.detach()
    finally:
        for p, req in zip(model.parameters(), saved_req):
            p.requires_grad_(req)
        model.train(was_training)


def _audit_physical_violations(
    x_orig_np: np.ndarray,
    x_adv_np: np.ndarray,
    spec: FDDAGSpec,
    repair_op: Any,
    atol: float = 1e-2,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute per-category physical violation rates + per-sample full FD-DAG validity."""
    idx_of = spec.index

    imm_idx = spec.indices(spec.immutable)
    imm_viol = np.max(np.abs(x_adv_np[:, imm_idx] - x_orig_np[:, imm_idx]), axis=1) > 1e-4

    env_idx = spec.indices(spec.env)
    env_viol = np.max(np.abs(x_adv_np[:, env_idx] - x_orig_np[:, env_idx]), axis=1) > 1e-4

    mono_idx = [idx_of(c) for c in spec.monotonic_nonneg_primitives]
    neg_or_shrink_prim = np.any(
        (x_adv_np[:, mono_idx] < -1e-4) | (x_adv_np[:, mono_idx] < x_orig_np[:, mono_idx] - 1e-4),
        axis=1,
    )

    df_adv = pd.DataFrame(x_adv_np, columns=spec.feature_names)
    sat = repair_op.check_satisfaction(df_adv)

    # Bhatia-Davis sample variance violation across the 6 CIC stat groups
    bd_viol = np.zeros(x_adv_np.shape[0], dtype=bool)
    n_fwd = np.maximum(0.0, np.round(x_adv_np[:, idx_of("Total Fwd Packet")]))
    n_bwd = np.maximum(0.0, np.round(x_adv_np[:, idx_of("Total Bwd packets")]))
    n_tot = n_fwd + n_bwd
    stat_groups = [
        ("Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Max", "Fwd Packet Length Std", n_fwd),
        ("Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Max", "Bwd Packet Length Std", n_bwd),
        ("Packet Length Min", "Packet Length Mean", "Packet Length Max", "Packet Length Std", n_tot),
        ("Flow IAT Min", "Flow IAT Mean", "Flow IAT Max", "Flow IAT Std", np.maximum(0.0, n_tot - 1.0)),
        ("Fwd IAT Min", "Fwd IAT Mean", "Fwd IAT Max", "Fwd IAT Std", np.maximum(0.0, n_fwd - 1.0)),
        ("Bwd IAT Min", "Bwd IAT Mean", "Bwd IAT Max", "Bwd IAT Std", np.maximum(0.0, n_bwd - 1.0)),
    ]
    for c_min, c_mean, c_max, c_std, cnt in stat_groups:
        lo = x_adv_np[:, idx_of(c_min)]
        mu = x_adv_np[:, idx_of(c_mean)]
        hi = x_adv_np[:, idx_of(c_max)]
        var = np.square(x_adv_np[:, idx_of(c_std)])
        m2 = cnt >= 2.0
        denom = np.where(m2, cnt - 1.0, 1.0)
        bd_cap = np.where(m2, (cnt / denom) * np.maximum(0.0, (hi - mu) * (mu - lo)), 0.0)
        bad_order = (cnt >= 1.0) & ((lo > mu + 1e-2) | (mu > hi + 1e-2))
        bad_bd = (cnt >= 2.0) & (var > bd_cap + 1e-2 * np.maximum(1.0, bd_cap))
        bad_single = (cnt <= 1.0) & (np.abs(x_adv_np[:, idx_of(c_std)]) > 1e-2)
        bd_viol |= bad_order | bad_bd | bad_single

    proto = x_adv_np[:, idx_of("Protocol")]
    is_tcp = np.abs(proto - 6.0) < 0.5
    fhdr = x_adv_np[:, idx_of("Fwd Header Length")]
    tcp_align_viol = is_tcp & (np.abs(fhdr - np.round(fhdr / 4.0) * 4.0) > 1e-2)

    all_dag_ok = (~imm_viol) & (~env_viol) & (~neg_or_shrink_prim) & (~bd_viol) & (~tcp_align_viol)

    metrics = {
        "immutable_violation_rate": float(np.mean(imm_viol)),
        "bwd_env_violation_rate": float(np.mean(env_viol)),
        "monotonic_nonneg_primitive_violation_rate": float(np.mean(neg_or_shrink_prim)),
        "bhatia_davis_sample_violation_rate": float(np.mean(bd_viol)),
        "tcp_4byte_align_violation_rate": float(np.mean(tcp_align_viol)),
        "fd_dag_overall_pass_rate": float(sat["overall_all_rules_pass_rate"]),
        "fd_dag_zero_violation_rate": float(1.0 - sat["overall_all_rules_pass_rate"]),
    }
    return metrics, all_dag_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RQ1 threat realism comparison on CIC-IDS2017.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "cic2017.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--eps-norm", type=float, default=0.5)
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT / "results" / "logs" / "rq1_threat_realism_cic2017.json"))
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    rt_cfg = cfg.get("runtime", {})
    device = configure_runtime(max_threads=int(rt_cfg.get("max_threads", 8)))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)

    parquet_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]
    splits_dir = PROJECT_ROOT / cfg["dataset"]["splits_dir"]
    with (splits_dir / "split_metadata.json").open("r", encoding="utf-8") as handle:
        split_meta = json.load(handle)

    splits = np.load(splits_dir / "splits.npz")
    train_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["train_idx"])
    cal_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["cal_idx"])
    strat_ds = ParquetFlowDataset(parquet_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])

    benign_idx = int(split_meta["benign_label_id"])
    num_classes = int(split_meta["num_classes"])
    class_weights_pop = {int(k): int(v) for k, v in split_meta["class_weights_pop"].items()}
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    eval_bs = int(rt_cfg.get("eval_batch_size", 4096))
    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]

    strat_x = strat_ds.x
    strat_x_np = strat_x.numpy()
    strat_y = strat_ds.y.numpy()
    strat_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(strat_y)}
    strat_dev = strat_x.to(device)

    train_cfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)
    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"

    results_by_method: dict[str, Any] = {}
    for method in METHODS:
        model = ResNet1D(
            norm=norm,
            in_dim=len(spec.feature_names),
            num_classes=num_classes,
            hidden_dim=int(train_cfg.get("hidden_dim", 256)),
            num_blocks=int(train_cfg.get("num_blocks", 3)),
            dropout=float(train_cfg.get("dropout", 0.15)),
        )
        ckpt_path = ckpt_dir / f"{SLUG_MAP[method]}_seed{args.seed}.pt"
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model = model.to(device).eval()

        cal_scores = 1.0 - _predict_probs_batched(model, cal_x_benign, device, eval_bs)[:, benign_idx]
        tau_001, _, n_b_cal = calibrate_threshold(cal_scores, target_fpr=0.001)

        clean_scores = 1.0 - _predict_probs_batched(model, strat_x, device, eval_bs)[:, benign_idx]

        # 3) FD-DAG v4 (10-restart Direction-Aware C-PGD)
        cpgd = DirectionAwareCPGD(
            model=model,
            repair_op=repair_op,
            benign_idx=benign_idx,
            steps=args.steps,
            step_size=step_size_vec,
            n_restarts=args.restarts,
            objective="margin",
            use_feasible_scale=True,
            projected_grad=False,
            seed=args.seed,
        )
        adv_dag_dev = cpgd.attack(strat_dev).detach()
        adv_dag = adv_dag_dev.cpu()

        # Strictly nested half-widths: cover both eps_norm * scale AND full FD-DAG per-sample delta
        with torch.no_grad():
            lo_d, hi_d, _ = repair_op.feasible_delta_bounds(strat_dev)
            bound_hw = torch.maximum(lo_d.abs(), hi_d.abs())
            dag_hw = (adv_dag_dev - strat_dev).abs()
            base_hw = float(args.eps_norm) * norm.scale.to(device=device, dtype=torch.float32).reshape(1, -1)
            nested_hw = torch.maximum(base_hw, torch.maximum(bound_hw, dag_hw)) + 1e-4

        # 2) Symmetric Constrained (No-DAG), warm-started from adv_dag so C_FD_DAG subseteq C_Sym
        adv_sym_dev = _symmetric_constrained_pgd_attack(
            model,
            strat_dev,
            nested_hw,
            spec,
            benign_idx,
            steps=args.steps,
            n_restarts=args.restarts,
            warm_start=adv_dag_dev,
            seed=args.seed,
        )
        adv_sym = adv_sym_dev.cpu()

        # 1) Unconstrained PGD-Linf, warm-started from adv_sym so C_Sym subseteq C_Unconstrained
        adv_unconst = _unconstrained_pgd_attack(
            model,
            strat_dev,
            nested_hw,
            benign_idx,
            steps=args.steps,
            n_restarts=args.restarts,
            warm_start=adv_sym_dev,
            seed=args.seed,
        ).cpu()

        threat_payload: dict[str, Any] = {}
        for t_name, adv_cpu in (
            ("Unconstrained_PGD_Linf", adv_unconst),
            ("Symmetric_Constrained_NoDAG", adv_sym),
            ("FD_DAG_v4_CPGD", adv_dag),
        ):
            adv_scores = 1.0 - _predict_probs_batched(model, adv_cpu, device, eval_bs)[:, benign_idx]
            em = compute_evasion_metrics(
                strat_y, clean_scores, adv_scores, tau=tau_001, benign_idx=benign_idx, class_weights_pop=strat_pop
            )
            viol_metrics, _ = _audit_physical_violations(strat_x_np, adv_cpu.numpy(), spec, cpu_rep)
            # Cleanly report FD-DAG-valid evasion rate via full rule pass gate
            sat_full = viol_metrics["fd_dag_overall_pass_rate"]
            threat_payload[t_name] = {
                "feature_space_evasion": {
                    "DR_clean": float(em["DR_clean"]),
                    "ER_conditional": em["ER_conditional"],
                    "ER_all": float(em["ER_all"]),
                    "ER_all_micro_pop": float(em["ER_all_micro_pop"]),
                    "ER_all_macro_pop": float(em["ER_all_macro_pop"]),
                },
                "physical_validity_audit": viol_metrics,
                "valid_all_rules_pass_rate": float(sat_full),
            }
            print(
                f"[RQ1 {method} | {t_name}] ER_all={em['ER_all']:.4f} "
                f"FD_DAG_pass={sat_full:.4f} imm_viol={viol_metrics['immutable_violation_rate']:.4f} "
                f"env_viol={viol_metrics['bwd_env_violation_rate']:.4f} "
                f"bd_viol={viol_metrics['bhatia_davis_sample_violation_rate']:.4f}",
                flush=True,
            )

        er_unc = threat_payload["Unconstrained_PGD_Linf"]["feature_space_evasion"]["ER_all"]
        er_sym = threat_payload["Symmetric_Constrained_NoDAG"]["feature_space_evasion"]["ER_all"]
        er_dag = threat_payload["FD_DAG_v4_CPGD"]["feature_space_evasion"]["ER_all"]
        assert er_unc + 0.005 >= er_sym, f"RQ1 nesting violation on {method}: unc={er_unc} < sym={er_sym}"
        assert er_sym + 0.005 >= er_dag, f"RQ1 nesting violation on {method}: sym={er_sym} < dag={er_dag}"

        results_by_method[method] = {
            "seed": int(args.seed),
            "tau_0.1pct": float(tau_001),
            "n_b_cal": int(n_b_cal),
            "threats": threat_payload,
        }

    out_payload = {
        "dataset": "cic2017",
        "seed": int(args.seed),
        "n_stratified_mal_flows": int(strat_x.shape[0]),
        "steps": int(args.steps),
        "eps_norm_unconstrained_and_symmetric": float(args.eps_norm),
        "methods": results_by_method,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(out_payload, handle, indent=2)
    print(f"Saved RQ1 threat realism audit to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
