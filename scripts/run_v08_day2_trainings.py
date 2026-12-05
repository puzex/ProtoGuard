"""Day 2-3 (v0.8): Train CPGD-AT+EMA(0.995) baseline + HD_Global_LA + HD_No_DstPort (strictly resuming)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import MaskedNIDSWrapper, _build_neural_architecture, _select_caa_subset
from scripts.run_v07_stage1_val_gate import train_hdcat_model
from scripts.run_v07_stage2_multiseed import (
    _aggregate_protoguard_summary,
    _eval_full_protoguard_seed,
    _load_locked_cfg,
)
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.eval.latency import benchmark_cpu_batch_throughput
from src.losses.ac_trades import ac_trades_loss
from src.losses.hd_cat import HDCATEMA
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed


def train_cpgd_at_with_ema(
    model: torch.nn.Module,
    train_ds: ParquetFlowDataset,
    norm: FixedAffineNorm,
    repair_op: Any,
    num_classes: int,
    benign_idx: int,
    train_cfg: dict[str, Any],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    seed: int,
    ema_decay: float = 0.995,
) -> tuple[torch.nn.Module, float]:
    """Train exact CPGD-AT objective with identical EMA(0.995) weight averaging."""
    set_global_seed(seed)
    epochs = int(train_cfg.get("epochs", 15))
    lr = float(train_cfg.get("lr", 1e-3))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    inner_steps = int(train_cfg.get("inner_steps", 5))
    use_feasible_scale = bool(train_cfg.get("use_feasible_scale", True))
    step_size_vec = float(train_cfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    model = model.to(device)
    loader = create_dataloader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    w_uniform = torch.ones(num_classes, dtype=torch.float32)
    beta_uniform = torch.ones(num_classes, dtype=torch.float32)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=float(train_cfg.get("eta_min", 1e-5))
        )
        if sched_name == "cosine"
        else None
    )
    ema = HDCATEMA(model, decay=ema_decay)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device=device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = ac_trades_loss(
                model=model,
                x_phys=xb,
                y=yb,
                benign_idx=benign_idx,
                w_class=w_uniform,
                beta_class=beta_uniform,
                repair_op=repair_op,
                k1=0.0,
                k2=0.0,
                steps=inner_steps,
                step_size=step_size_vec,
                unidirectional=False,
                suppress_mode="none",
                use_kl=True,
                use_feasible_scale=use_feasible_scale,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite CPGD-AT+EMA loss: {loss}")
            loss.backward()
            optimizer.step()
            ema.update(model)
        if scheduler is not None:
            scheduler.step()

    ema.apply_to(model)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), float(time.perf_counter() - t0)


def _load_ds_context(ds: str) -> dict[str, Any]:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / f"{ds}.yaml").read_text(encoding="utf-8"))
    spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)
    cpu_rep = build_repair_operator(spec, compile_cuda=False)
    meta = json.loads((PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "split_metadata.json").read_text(encoding="utf-8"))
    splits = np.load(PROJECT_ROOT / cfg["dataset"]["splits_dir"] / "splits.npz")
    pq_path = PROJECT_ROOT / cfg["dataset"]["parquet_path"]

    train_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["train_idx"])
    cal_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["cal_idx"])
    test_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["test_idx"])
    strat_ds = ParquetFlowDataset(pq_path, spec.feature_names, indices=splits["stratified_mal_test_idx"])
    norm = FixedAffineNorm.from_data(train_ds.x, mode=str(cfg["model"].get("norm_mode", "standard")))
    benign_idx = int(meta["benign_label_id"])
    num_classes = int(meta["num_classes"])
    minority_classes = [int(x) for x in meta["minority_classes"]]
    class_counts = np.bincount(train_ds.y.numpy(), minlength=num_classes)
    class_weights_pop = {int(k): int(v) for k, v in meta["class_weights_pop"].items()}
    tcfg = {**cfg.get("model", {}), **cfg.get("training", {})}
    eval_bs = int(cfg["runtime"].get("eval_batch_size", 4096))
    batch_size = int(cfg["runtime"].get("train_batch_size", 1024))
    num_workers = int(cfg["runtime"].get("num_workers", 4))
    step_scale = float(tcfg.get("step_size_scale", 0.25))

    cal_x_benign = cal_ds.x[cal_ds.y.numpy() == benign_idx]
    test_b_groups = None
    if ds in ("cic2017", "ciciot2023"):
        grp_col = pq.read_table(pq_path, columns=["session_group_id"])["session_group_id"].to_numpy()
        test_b_groups = grp_col[splits["test_idx"]][test_ds.y.numpy() == benign_idx]

    strat_x, strat_y = strat_ds.x, strat_ds.y.numpy()
    caa_sub_x, caa_sub_y, caa_in_strat_idx = _select_caa_subset(strat_x, strat_y, max_per_class=25, seed=2025)
    x_ref_np = train_ds.x[: min(2048, len(train_ds))].numpy()

    return {
        "spec": spec,
        "repair_op": repair_op,
        "cpu_rep": cpu_rep,
        "train_ds": train_ds,
        "test_ds": test_ds,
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
        "step_scale": step_scale,
        "cal_x_benign": cal_x_benign,
        "test_b_groups": test_b_groups,
        "strat_x": strat_x,
        "strat_y": strat_y,
        "caa_sub_x": caa_sub_x,
        "caa_sub_y": caa_sub_y,
        "caa_in_strat_idx": caa_in_strat_idx,
        "x_ref_np": x_ref_np,
    }


def run_cpgd_at_ema_all_datasets(device: torch.device, n_jobs: int) -> None:
    ds_specs = [
        ("cic2017", list(range(42, 50)), [42, 43, 44, 45, 46]),
        ("unsw_nb15", [42, 43, 44, 45, 46], [42, 43, 44, 45, 46]),
        ("ciciot2023", [42, 43, 44], [42, 43, 44]),
    ]
    for ds, seeds, summary_seeds in ds_specs:
        ctx = _load_ds_context(ds)
        ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / f"main_{ds}"
        log_dir = PROJECT_ROOT / "results" / "logs" / f"main_{ds}"
        ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / ds
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        ps_dir.mkdir(parents=True, exist_ok=True)

        recs: dict[int, dict[str, Any]] = {}
        for s in seeds:
            ckpt_p = ckpt_dir / f"cpgd_at_ema_seed{s}.pt"
            log_p = log_dir / f"cpgd_at_ema_seed{s}.json"
            ps_p = ps_dir / f"cpgd_at_ema_seed{s}.parquet"
            if ckpt_p.exists() and log_p.exists() and ps_p.exists():
                old = json.loads(log_p.read_text(encoding="utf-8"))
                if old.get("trainer") == "cpgd_at_ema_v08":
                    recs[s] = old
                    print(f"[{ds} RESUME] CPGD-AT+EMA seed={s}", flush=True)
                    continue

            mod = _build_neural_architecture("CPGD-AT", ctx["norm"], ctx["spec"], ctx["num_classes"], ctx["tcfg"])
            mod, tr_s = train_cpgd_at_with_ema(
                mod, ctx["train_ds"], ctx["norm"], ctx["repair_op"], ctx["num_classes"], ctx["benign_idx"],
                ctx["tcfg"], device, ctx["batch_size"], ctx["num_workers"], seed=s, ema_decay=0.995,
            )
            torch.save(mod.state_dict(), ckpt_p)
            rec = _eval_full_protoguard_seed(
                mod, ds, ctx["spec"], ctx["repair_op"], ctx["cpu_rep"], ctx["norm"], ctx["cal_x_benign"],
                ctx["test_ds"], ctx["test_b_groups"], ctx["strat_x"], ctx["strat_y"], ctx["caa_sub_x"],
                ctx["caa_sub_y"], ctx["caa_in_strat_idx"], ctx["x_ref_np"], ctx["benign_idx"],
                ctx["minority_classes"], ctx["class_weights_pop"], device, ctx["eval_bs"],
                ctx["step_scale"], tr_s, s, ps_p, {"ema_decay": 0.995}, n_jobs=n_jobs,
            )
            rec["method"] = "CPGD-AT+EMA"
            rec["trainer"] = "cpgd_at_ema_v08"
            log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            recs[s] = rec
            f0 = rec["fpr_0.1pct"]
            print(
                f"[{ds} CPGD-AT+EMA s={s}] F1={rec['clean_macro_f1']:.4f} FPR={f0['test_fpr_ci']['fpr']*100:.3f}% "
                f"MinF={f0['minority_fine_recall']*100:.2f}% Union_unw={f0['union']['ER_conditional']*100:.2f}% "
                f"Union_mic={f0['union']['ER_conditional_micro_pop']*100:.2f}%",
                flush=True,
            )

        sum_p = PROJECT_ROOT / "results" / "logs" / f"main_{ds}_summary.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8"))
        summary["methods"]["CPGD-AT+EMA"] = _aggregate_protoguard_summary([recs[s] for s in summary_seeds])
        if ds == "ciciot2023" and "same_hw_cpu_latency_seed42" in summary:
            mod42 = _build_neural_architecture("CPGD-AT", ctx["norm"], ctx["spec"], ctx["num_classes"], ctx["tcfg"]).to("cpu")
            mod42.load_state_dict(torch.load(ckpt_dir / "cpgd_at_ema_seed42.pt", map_location="cpu", weights_only=True))
            mod42.eval()
            summary["same_hw_cpu_latency_seed42"]["CPGD-AT+EMA"] = {
                "cpu_8t_b256": benchmark_cpu_batch_throughput(mod42, ctx["test_ds"].x[:256], n_threads=8, n_warmup=10, n_iters=60)
            }
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Updated {sum_p} with CPGD-AT+EMA", flush=True)


def run_global_la_ablation(locked_cfg: dict[str, Any], device: torch.device, n_jobs: int) -> None:
    abl_p = PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json"
    abl = json.loads(abl_p.read_text(encoding="utf-8"))
    for ds in ("cic2017", "unsw_nb15"):
        ctx = _load_ds_context(ds)
        ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / f"v07_ablations_{ds}"
        log_dir = PROJECT_ROOT / "results" / "logs" / f"v07_ablations_{ds}"
        ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / f"v07_ablations_{ds}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        ps_dir.mkdir(parents=True, exist_ok=True)

        recs: list[dict[str, Any]] = []
        for s in (42, 43, 44):
            ckpt_p = ckpt_dir / f"HD_Global_LA_seed{s}.pt"
            log_p = log_dir / f"HD_Global_LA_seed{s}.json"
            ps_p = ps_dir / f"HD_Global_LA_seed{s}.parquet"
            if ckpt_p.exists() and log_p.exists() and ps_p.exists():
                old = json.loads(log_p.read_text(encoding="utf-8"))
                if old.get("trainer") == "hd_global_la_v08":
                    recs.append(old)
                    print(f"[{ds} RESUME] HD_Global_LA seed={s}", flush=True)
                    continue

            mod = _build_neural_architecture("ProtoGuard", ctx["norm"], ctx["spec"], ctx["num_classes"], ctx["tcfg"])
            mod, tr_s = train_hdcat_model(
                mod, ctx["train_ds"], ctx["norm"], ctx["repair_op"], ctx["num_classes"], ctx["benign_idx"],
                ctx["class_counts"], ctx["tcfg"], device, ctx["batch_size"], ctx["num_workers"], seed=s,
                tau_la=locked_cfg["tau_la"], eta=locked_cfg["eta"], mu_ema=locked_cfg["mu_ema"],
                lambda_fine=locked_cfg["lambda_fine"], alpha_in=locked_cfg["alpha_in"],
                use_ema=True, global_la=True,
            )
            torch.save(mod.state_dict(), ckpt_p)
            rec = _eval_full_protoguard_seed(
                mod, ds, ctx["spec"], ctx["repair_op"], ctx["cpu_rep"], ctx["norm"], ctx["cal_x_benign"],
                ctx["test_ds"], ctx["test_b_groups"], ctx["strat_x"], ctx["strat_y"], ctx["caa_sub_x"],
                ctx["caa_sub_y"], ctx["caa_in_strat_idx"], ctx["x_ref_np"], ctx["benign_idx"],
                ctx["minority_classes"], ctx["class_weights_pop"], device, ctx["eval_bs"],
                ctx["step_scale"], tr_s, s, ps_p, {**locked_cfg, "global_la": True}, n_jobs=n_jobs,
            )
            rec["method"] = "HD_Global_LA"
            rec["trainer"] = "hd_global_la_v08"
            log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            recs.append(rec)
            f0 = rec["fpr_0.1pct"]
            print(
                f"[{ds} HD_Global_LA s={s}] F1={rec['clean_macro_f1']:.4f} FPR={f0['test_fpr_ci']['fpr']*100:.3f}% "
                f"MinF={f0['minority_fine_recall']*100:.2f}% Union_cond={f0['union']['ER_conditional']*100:.2f}%",
                flush=True,
            )

        abl["datasets"][ds]["HD_Global_LA"] = _aggregate_protoguard_summary(recs)
        abl_p.write_text(json.dumps(abl, indent=2), encoding="utf-8")
        print(f"Updated {abl_p} with {ds} HD_Global_LA", flush=True)


def run_hd_no_dstport(locked_cfg: dict[str, Any], device: torch.device, n_jobs: int) -> None:
    abl_p = PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json"
    abl = json.loads(abl_p.read_text(encoding="utf-8"))
    ctx = _load_ds_context("cic2017")
    spec = ctx["spec"]
    in_dim = len(spec.feature_names)
    dst_idx = spec.index("Dst Port")
    keep_mask = torch.ones(in_dim, dtype=torch.float32)
    keep_mask[dst_idx] = 0.0

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "v07_ablations_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "v07_ablations_cic2017"
    ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / "v07_ablations_cic2017"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ps_dir.mkdir(parents=True, exist_ok=True)

    recs: list[dict[str, Any]] = []
    for s in (42, 43, 44):
        ckpt_p = ckpt_dir / f"HD_No_DstPort_seed{s}.pt"
        log_p = log_dir / f"HD_No_DstPort_seed{s}.json"
        ps_p = ps_dir / f"HD_No_DstPort_seed{s}.parquet"
        if ckpt_p.exists() and log_p.exists() and ps_p.exists():
            old = json.loads(log_p.read_text(encoding="utf-8"))
            if old.get("trainer") == "hd_no_dstport_v08":
                recs.append(old)
                print(f"[cic2017 RESUME] HD_No_DstPort seed={s}", flush=True)
                continue

        base = _build_neural_architecture("ProtoGuard", ctx["norm"], spec, ctx["num_classes"], ctx["tcfg"])
        mod = MaskedNIDSWrapper(base, keep_mask)
        mod, tr_s = train_hdcat_model(
            mod, ctx["train_ds"], ctx["norm"], ctx["repair_op"], ctx["num_classes"], ctx["benign_idx"],
            ctx["class_counts"], ctx["tcfg"], device, ctx["batch_size"], ctx["num_workers"], seed=s,
            tau_la=locked_cfg["tau_la"], eta=locked_cfg["eta"], mu_ema=locked_cfg["mu_ema"],
            lambda_fine=locked_cfg["lambda_fine"], alpha_in=locked_cfg["alpha_in"],
            use_ema=True, global_la=False,
        )
        torch.save(mod.state_dict(), ckpt_p)
        rec = _eval_full_protoguard_seed(
            mod, "cic2017", spec, ctx["repair_op"], ctx["cpu_rep"], ctx["norm"], ctx["cal_x_benign"],
            ctx["test_ds"], ctx["test_b_groups"], ctx["strat_x"], ctx["strat_y"], ctx["caa_sub_x"],
            ctx["caa_sub_y"], ctx["caa_in_strat_idx"], ctx["x_ref_np"], ctx["benign_idx"],
            ctx["minority_classes"], ctx["class_weights_pop"], device, ctx["eval_bs"],
            ctx["step_scale"], tr_s, s, ps_p, {**locked_cfg, "mask_dst_port": True}, n_jobs=n_jobs,
        )
        rec["method"] = "HD_No_DstPort"
        rec["trainer"] = "hd_no_dstport_v08"
        log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        recs.append(rec)
        f0 = rec["fpr_0.1pct"]
        print(
            f"[cic2017 HD_No_DstPort s={s}] F1={rec['clean_macro_f1']:.4f} FPR={f0['test_fpr_ci']['fpr']*100:.3f}% "
            f"MinF={f0['minority_fine_recall']*100:.2f}% Union_cond={f0['union']['ER_conditional']*100:.2f}%",
            flush=True,
        )

    abl["datasets"]["cic2017"]["HD_No_DstPort"] = _aggregate_protoguard_summary(recs)
    abl_p.write_text(json.dumps(abl, indent=2), encoding="utf-8")
    print(f"Updated {abl_p} with cic2017 HD_No_DstPort", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 2-3 v0.8 trainings.")
    parser.add_argument("--part", choices=["cpgd_ema", "global_la", "hd_nodstport", "all"], default="all")
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    device = configure_runtime(max_threads=8)
    locked_cfg = _load_locked_cfg()

    if args.part in ("cpgd_ema", "all"):
        run_cpgd_at_ema_all_datasets(device, args.n_jobs)
    if args.part in ("global_la", "all"):
        run_global_la_ablation(locked_cfg, device, args.n_jobs)
    if args.part in ("hd_nodstport", "all"):
        run_hd_no_dstport(locked_cfg, device, args.n_jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
