"""Step 1 (v0.9): Train CPGD-AT_No_DstPort and CPGD-AT+EMA_No_DstPort (CIC-IDS2017, n=3 paired seeds 42-44)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import MaskedNIDSWrapper, _build_neural_architecture
from scripts.run_v07_stage2_multiseed import _aggregate_protoguard_summary, _eval_full_protoguard_seed
from scripts.run_v08_day2_trainings import _load_ds_context
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.losses.ac_trades import ac_trades_loss
from src.losses.hd_cat import HDCATEMA
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed


def train_cpgd_at_variant(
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
    use_ema: bool,
    ema_decay: float = 0.995,
) -> tuple[torch.nn.Module, float]:
    """Train exact CPGD-AT objective with optional EMA(0.995) weight averaging."""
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
    ema = HDCATEMA(model, decay=ema_decay) if use_ema else None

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
                raise FloatingPointError(f"Non-finite CPGD-AT variant loss (use_ema={use_ema}): {loss}")
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
        if scheduler is not None:
            scheduler.step()

    if ema is not None:
        ema.apply_to(model)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return model.eval(), float(time.perf_counter() - t0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train DstPort-masked CPGD-AT and CPGD-AT+EMA baselines on CIC-IDS2017.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()

    device = configure_runtime(max_threads=8)
    ctx = _load_ds_context("cic2017")
    spec = ctx["spec"]
    keep_mask = torch.ones(len(spec.feature_names), dtype=torch.float32)
    keep_mask[spec.index("Dst Port")] = 0.0

    abl_p = PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json"
    abl = json.loads(abl_p.read_text(encoding="utf-8"))

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "v07_ablations_cic2017"
    log_dir = PROJECT_ROOT / "results" / "logs" / "v07_ablations_cic2017"
    ps_dir = PROJECT_ROOT / "results" / "logs" / "per_sample_eval" / "v07_ablations_cic2017"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    ps_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        ("CPGD-AT_No_DstPort", "CPGD_AT_No_DstPort", "cpgd_at_no_dstport_v09", False),
        ("CPGD-AT+EMA_No_DstPort", "CPGD_AT_EMA_No_DstPort", "cpgd_at_ema_no_dstport_v09", True),
    ]
    for disp_name, file_slug, trainer_tag, use_ema in variants:
        recs: list[dict[str, Any]] = []
        for s in args.seeds:
            ckpt_p = ckpt_dir / f"{file_slug}_seed{s}.pt"
            log_p = log_dir / f"{file_slug}_seed{s}.json"
            ps_p = ps_dir / f"{file_slug}_seed{s}.parquet"
            if ckpt_p.exists() and log_p.exists() and ps_p.exists():
                old = json.loads(log_p.read_text(encoding="utf-8"))
                if old.get("trainer") == trainer_tag:
                    recs.append(old)
                    print(f"[cic2017 RESUME] {disp_name} seed={s}", flush=True)
                    continue

            base = _build_neural_architecture("CPGD-AT", copy.deepcopy(ctx["norm"]), spec, ctx["num_classes"], ctx["tcfg"])
            mod = MaskedNIDSWrapper(base, keep_mask)
            mod, tr_s = train_cpgd_at_variant(
                mod, ctx["train_ds"], ctx["norm"], ctx["repair_op"], ctx["num_classes"], ctx["benign_idx"],
                ctx["tcfg"], device, ctx["batch_size"], ctx["num_workers"], seed=s, use_ema=use_ema, ema_decay=0.995,
            )
            torch.save(mod.state_dict(), ckpt_p)
            extra = {"mask_dst_port": True, "use_ema": use_ema, **({"ema_decay": 0.995} if use_ema else {})}
            rec = _eval_full_protoguard_seed(
                mod, "cic2017", spec, ctx["repair_op"], ctx["cpu_rep"], ctx["norm"], ctx["cal_x_benign"],
                ctx["test_ds"], ctx["test_b_groups"], ctx["strat_x"], ctx["strat_y"], ctx["caa_sub_x"],
                ctx["caa_sub_y"], ctx["caa_in_strat_idx"], ctx["x_ref_np"], ctx["benign_idx"],
                ctx["minority_classes"], ctx["class_weights_pop"], device, ctx["eval_bs"],
                ctx["step_scale"], tr_s, s, ps_p, extra, n_jobs=args.n_jobs,
            )
            rec["method"] = disp_name
            rec["trainer"] = trainer_tag
            log_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            recs.append(rec)
            f0 = rec["fpr_0.1pct"]
            print(
                f"[cic2017 {disp_name} s={s}] F1={rec['clean_macro_f1']:.4f} FPR={f0['test_fpr_ci']['fpr']*100:.3f}% "
                f"MinF={f0['minority_fine_recall']*100:.2f}% Union_cond={f0['union']['ER_conditional']*100:.2f}% "
                f"Union_mic={f0['union']['ER_conditional_micro_pop']*100:.2f}%",
                flush=True,
            )

        abl["datasets"]["cic2017"][disp_name] = _aggregate_protoguard_summary(recs)
        abl_p.write_text(json.dumps(abl, indent=2), encoding="utf-8")
        print(f"Updated {abl_p} with cic2017 {disp_name}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
