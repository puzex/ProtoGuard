"""Stage 1 (v0.7): HD-CAT validation-only hyperparameter scan & Day-3 hard stop-loss gate (ZERO test_idx access)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import (
    _build_neural_architecture,
    _predict_probs_batched,
    _select_caa_subset,
)
from scripts.run_v06_stage0_reeval import _multiscale_cpgd
from src.attacks.tb_adapter import run_caa_attack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.eval.calibration import calibrate_threshold
from src.eval.metrics import compute_evasion_metrics, compute_minority_recall, compute_union_evasion
from src.losses.hd_cat import HDCATEMA, HDCATLoss, hd_cat_step
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed

CANDIDATE_CONFIGS = [
    {"name": "cfg1_la060_eta020_ema995", "tau_la": 0.60, "eta": 0.20, "mu_ema": 0.995, "lambda_fine": 0.5, "alpha_in": 0.1},
    {"name": "cfg2_la060_eta020_ema999", "tau_la": 0.60, "eta": 0.20, "mu_ema": 0.999, "lambda_fine": 0.5, "alpha_in": 0.1},
    {"name": "cfg3_la060_eta035_ema995", "tau_la": 0.60, "eta": 0.35, "mu_ema": 0.995, "lambda_fine": 0.5, "alpha_in": 0.1},
    {"name": "cfg4_la085_eta020_ema995", "tau_la": 0.85, "eta": 0.20, "mu_ema": 0.995, "lambda_fine": 0.5, "alpha_in": 0.1},
    {"name": "cfg5_la085_eta020_ema999", "tau_la": 0.85, "eta": 0.20, "mu_ema": 0.999, "lambda_fine": 0.5, "alpha_in": 0.1},
    {"name": "cfg6_la085_eta035_ema999", "tau_la": 0.85, "eta": 0.35, "mu_ema": 0.999, "lambda_fine": 0.5, "alpha_in": 0.1},
]

REFINE_CONFIGS = [
    {"name": "cfg7_la072_eta020_ema995", "tau_la": 0.72, "eta": 0.20, "mu_ema": 0.995, "lambda_fine": 0.5, "alpha_in": 0.1},
    {"name": "cfg8_la075_eta025_ema995", "tau_la": 0.75, "eta": 0.25, "mu_ema": 0.995, "lambda_fine": 0.5, "alpha_in": 0.1},
]

FALLBACK_CONFIG = {
    "name": "cfg9_la070_eta020_ema995_lf06",
    "tau_la": 0.70,
    "eta": 0.20,
    "mu_ema": 0.995,
    "lambda_fine": 0.6,
    "alpha_in": 0.1,
}


def train_hdcat_model(
    model: torch.nn.Module,
    train_ds: ParquetFlowDataset,
    norm: FixedAffineNorm,
    repair_op: Any,
    num_classes: int,
    benign_idx: int,
    class_counts: np.ndarray,
    train_cfg: dict[str, Any],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
    *,
    tau_la: float = 0.75,
    eta: float = 0.25,
    mu_ema: float = 0.995,
    lambda_fine: float = 0.5,
    alpha_in: float = 0.1,
    use_ema: bool = True,
    global_la: bool = False,
) -> tuple[torch.nn.Module, float]:
    """Train a ResNet-1D or MLP backbone using HD-CAT loss + optional EMA."""
    set_global_seed(seed)
    epochs = int(train_cfg.get("epochs", 15))
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    inner_steps = int(train_cfg.get("inner_steps", 5))
    step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    model = model.to(device)
    loader = create_dataloader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    loss_fn = HDCATLoss(
        benign_idx=benign_idx,
        mal_class_counts=torch.from_numpy(class_counts),
        tau_la=tau_la,
        eta=eta,
        lambda_fine=lambda_fine,
        global_la=global_la,
    ).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=float(train_cfg.get("eta_min", 1e-5))
    )
    ema = HDCATEMA(model, decay=mu_ema) if use_ema else None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = hd_cat_step(
                model=model,
                x_phys=xb,
                y=yb,
                loss_fn=loss_fn,
                repair_op=repair_op,
                step_size=step_size_vec,
                steps=inner_steps,
                alpha_in=alpha_in,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite HD-CAT loss: {loss}")
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
        scheduler.step()

    if ema is not None:
        ema.apply_to(model)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), float(time.perf_counter() - t0)


def _eval_on_val(
    model: torch.nn.Module,
    spec: Any,
    repair_op: Any,
    cpu_rep: Any,
    norm: FixedAffineNorm,
    cal_x_benign: torch.Tensor,
    val_ds: ParquetFlowDataset,
    val_sub_x: torch.Tensor,
    val_sub_y: np.ndarray,
    x_ref_np: np.ndarray,
    benign_idx: int,
    minority_classes: list[int],
    class_weights_pop: dict[int, int],
    device: torch.device,
    eval_bs: int,
    step_size_scale: float,
    n_jobs: int = 4,
) -> dict[str, Any]:
    cal_sc = 1.0 - _predict_probs_batched(model, cal_x_benign, device, eval_bs)[:, benign_idx]
    tau, _, _ = calibrate_threshold(cal_sc, target_fpr=0.001)

    val_probs = _predict_probs_batched(model, val_ds.x, device, eval_bs)
    val_y = val_ds.y.numpy()
    val_sc = 1.0 - val_probs[:, benign_idx]
    val_fpr = float((val_sc[val_y == benign_idx] >= tau).mean())
    val_dr = float((val_sc[val_y != benign_idx] >= tau).mean())
    macro_f1 = float(f1_score(val_y, np.argmax(val_probs, axis=1), average="macro"))
    min_rec = compute_minority_recall(val_y, val_probs, tau=tau, benign_idx=benign_idx, minority_classes=minority_classes)

    val_sub_pop = {int(c): class_weights_pop[int(c)] for c in np.unique(val_sub_y)}
    clean_sub_sc = 1.0 - _predict_probs_batched(model, val_sub_x, device, eval_bs)[:, benign_idx]
    step_vec = float(step_size_scale) * norm.scale.to(device)
    cpgd_sc = _multiscale_cpgd(model, val_sub_x, repair_op, benign_idx, step_vec, device, eval_bs, seed=42, steps=40)
    x_caa_adv, _ = run_caa_attack(
        model=model, x_mal_phys=val_sub_x, repair_op=cpu_rep, spec=spec, benign_idx=benign_idx,
        tau=tau, x_ref=x_ref_np, eps=1.0, steps=40, n_restarts=4, n_gen=15, n_offsprings=25, n_jobs=n_jobs, seed=42,
    )
    caa_sc = 1.0 - _predict_probs_batched(model, torch.from_numpy(x_caa_adv), device, eval_bs)[:, benign_idx]

    cpgd_m = compute_evasion_metrics(val_sub_y, clean_sub_sc, cpgd_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=val_sub_pop)
    caa_m = compute_evasion_metrics(val_sub_y, clean_sub_sc, caa_sc, tau=tau, benign_idx=benign_idx, class_weights_pop=val_sub_pop)
    union_m = compute_union_evasion(
        val_sub_y, clean_sub_sc, {"caa": caa_sc, "cpgd": cpgd_sc}, tau=tau, benign_idx=benign_idx, class_weights_pop=val_sub_pop
    )
    assert union_m["ER_conditional"] + 1e-12 >= max(caa_m["ER_conditional"], cpgd_m["ER_conditional"])
    return {
        "tau_0.1pct": float(tau),
        "val_fpr": val_fpr,
        "DR_clean": val_dr,
        "clean_macro_f1": macro_f1,
        "minority_alert_recall": float(min_rec["minority_alert_recall"]),
        "minority_fine_recall": float(min_rec["minority_fine_recall"]),
        "caa_er_cond": float(caa_m["ER_conditional"]),
        "caa_er_all": float(caa_m["ER_all"]),
        "cpgd_er_cond": float(cpgd_m["ER_conditional"]),
        "union_er_cond": float(union_m["ER_conditional"]),
        "union_er_all": float(union_m["ER_all"]),
        "union_micro_cond": float(union_m["ER_conditional_micro_pop"]),
        "union_micro_all": float(union_m["ER_all_micro_pop"]),
    }


def _load_val_context(ds: str, device: torch.device) -> dict[str, Any]:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / f"{ds}.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    # STRICT ANTI-LEAKAGE: only train_idx, cal_idx, val_idx (NEVER test_idx)
    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    val_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["val_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_counts = np.bincount(train_ds.y.numpy(), minlength=num_classes)
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg["model"], **cfg["training"]}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))
    batch_size = int(cfg["runtime"].get("train_batch_size", 1024))
    num_workers = int(cfg["runtime"].get("num_workers", 4))

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    val_mal_mask = val_ds.y.numpy() != benign_idx
    val_sub_x, val_sub_y, _ = _select_caa_subset(val_ds.x[val_mal_mask], val_ds.y.numpy()[val_mal_mask], max_per_class=25, seed=2025)
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

    return {
        "spec": spec,
        "repair_op": repair_op,
        "cpu_rep": cpu_rep,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "norm": norm,
        "benign_idx": benign_idx,
        "num_classes": num_classes,
        "minority_classes": minority_classes,
        "class_counts": class_counts,
        "class_weights_pop": class_weights_pop,
        "tcfg": tcfg,
        "eval_bs": eval_bs,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "cal_x_benign": cal_x_benign,
        "val_sub_x": val_sub_x,
        "val_sub_y": val_sub_y,
        "x_ref_np": x_ref_np,
    }


def _run_one_candidate(ds: str, ctx: dict[str, Any], c: dict[str, Any], device: torch.device) -> dict[str, Any]:
    mod = _build_neural_architecture("ProtoGuard", ctx["norm"], ctx["spec"], ctx["num_classes"], ctx["tcfg"])
    mod, tr_s = train_hdcat_model(
        mod,
        ctx["train_ds"],
        ctx["norm"],
        ctx["repair_op"],
        ctx["num_classes"],
        ctx["benign_idx"],
        ctx["class_counts"],
        ctx["tcfg"],
        device,
        ctx["batch_size"],
        ctx["num_workers"],
        seed=42,
        tau_la=c["tau_la"],
        eta=c["eta"],
        mu_ema=c["mu_ema"],
        lambda_fine=c["lambda_fine"],
        alpha_in=c["alpha_in"],
        use_ema=True,
    )
    ev = _eval_on_val(
        mod,
        ctx["spec"],
        ctx["repair_op"],
        ctx["cpu_rep"],
        ctx["norm"],
        ctx["cal_x_benign"],
        ctx["val_ds"],
        ctx["val_sub_x"],
        ctx["val_sub_y"],
        ctx["x_ref_np"],
        ctx["benign_idx"],
        ctx["minority_classes"],
        ctx["class_weights_pop"],
        device,
        ctx["eval_bs"],
        float(ctx["tcfg"].get("step_size_scale", 0.25)),
    )
    gate_pass = (
        ev["union_micro_cond"] <= 0.025
        and ev["union_er_cond"] <= 0.050
        and ev["minority_fine_recall"] >= 0.880
        and ev["clean_macro_f1"] >= 0.850
    ) if ds == "cic2017" else None
    entry = {**c, "train_seconds": tr_s, "cic_gate_pass": gate_pass, **ev}
    print(
        f"[{ds} {c['name']}] F1={ev['clean_macro_f1']:.4f} FPR={ev['val_fpr']*100:.3f}% MinF={ev['minority_fine_recall']*100:.2f}% "
        f"Union_unw={ev['union_er_cond']*100:.2f}% Union_mic={ev['union_micro_cond']*100:.2f}% gate={gate_pass}",
        flush=True,
    )
    return entry


def _select_best_config(results: dict[str, Any]) -> None:
    cic_cands = results["datasets"]["cic2017"]["candidates"]
    unsw_by_name = {c["name"]: c for c in results["datasets"]["unsw_nb15"]["candidates"]}
    passing = [i for i, c in enumerate(cic_cands) if c["cic_gate_pass"] and c["name"] in unsw_by_name]
    if passing:
        best_idx = min(
            passing,
            key=lambda i: (
                cic_cands[i]["union_micro_cond"]
                + cic_cands[i]["union_er_cond"]
                + 0.5 * unsw_by_name[cic_cands[i]["name"]]["union_er_cond"]
                - 0.1 * cic_cands[i]["clean_macro_f1"]
            ),
        )
        results["selected_config"] = {
            "index": best_idx,
            **{k: cic_cands[best_idx][k] for k in ("name", "tau_la", "eta", "mu_ema", "lambda_fine", "alpha_in")},
            "gate_passed": True,
        }
    else:
        results["selected_config"] = {"gate_passed": False}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 HD-CAT validation gate.")
    parser.add_argument("--refine", action="store_true", help="Preserve cfg1..cfg6 and run cfg7..cfg8 (+fallback cfg9).")
    args = parser.parse_args()

    device = configure_runtime(max_threads=8)
    out_p = PROJECT_ROOT / "results" / "logs" / "v07_stage1_val_gate.json"

    if args.refine and out_p.exists():
        results = json.loads(out_p.read_text(encoding="utf-8"))
        cic_ctx = _load_val_context("cic2017", device)
        existing_cic = {c["name"] for c in results["datasets"]["cic2017"]["candidates"]}
        run_cands = []
        for c in REFINE_CONFIGS:
            run_cands.append(c)
            if c["name"] not in existing_cic:
                results["datasets"]["cic2017"]["candidates"].append(_run_one_candidate("cic2017", cic_ctx, c, device))
        any_new_pass = any(
            c["cic_gate_pass"]
            for c in results["datasets"]["cic2017"]["candidates"]
            if c["name"] in {x["name"] for x in REFINE_CONFIGS}
        )
        if not any_new_pass:
            run_cands.append(FALLBACK_CONFIG)
            if FALLBACK_CONFIG["name"] not in existing_cic:
                results["datasets"]["cic2017"]["candidates"].append(
                    _run_one_candidate("cic2017", cic_ctx, FALLBACK_CONFIG, device)
                )

        unsw_ctx = _load_val_context("unsw_nb15", device)
        existing_unsw = {c["name"] for c in results["datasets"]["unsw_nb15"]["candidates"]}
        for c in run_cands:
            if c["name"] not in existing_unsw:
                results["datasets"]["unsw_nb15"]["candidates"].append(_run_one_candidate("unsw_nb15", unsw_ctx, c, device))

        _select_best_config(results)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Updated Stage 1 validation gate report at {out_p} | gate_passed={results['selected_config']['gate_passed']}", flush=True)
        return 0

    results: dict[str, Any] = {"datasets": {}}
    for ds in ("cic2017", "unsw_nb15"):
        ctx = _load_val_context(ds, device)
        cpgd_ref = _build_neural_architecture("CPGD-AT", ctx["norm"], ctx["spec"], ctx["num_classes"], ctx["tcfg"]).to(device)
        cpgd_ref.load_state_dict(torch.load(PROJECT_ROOT / f"results/checkpoints/main_{ds}/cpgd_at_seed42.pt", map_location=device, weights_only=True))
        cpgd_ref.eval()
        cpgd_val = _eval_on_val(
            cpgd_ref, ctx["spec"], ctx["repair_op"], ctx["cpu_rep"], ctx["norm"], ctx["cal_x_benign"], ctx["val_ds"],
            ctx["val_sub_x"], ctx["val_sub_y"], ctx["x_ref_np"], ctx["benign_idx"], ctx["minority_classes"],
            ctx["class_weights_pop"], device, ctx["eval_bs"], float(ctx["tcfg"].get("step_size_scale", 0.25)),
        )
        print(
            f"[{ds} REF CPGD-AT val] F1={cpgd_val['clean_macro_f1']:.4f} MinF={cpgd_val['minority_fine_recall']*100:.2f}% "
            f"Union_unw={cpgd_val['union_er_cond']*100:.2f}% Union_mic={cpgd_val['union_micro_cond']*100:.2f}%",
            flush=True,
        )
        cfg_res = [_run_one_candidate(ds, ctx, c, device) for c in CANDIDATE_CONFIGS]
        results["datasets"][ds] = {
            "n_val_sub": int(len(ctx["val_sub_y"])),
            "ref_cpgd_at_seed42": cpgd_val,
            "candidates": cfg_res,
        }

    _select_best_config(results)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved Stage 1 validation gate report to {out_p} | gate_passed={results['selected_config']['gate_passed']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
