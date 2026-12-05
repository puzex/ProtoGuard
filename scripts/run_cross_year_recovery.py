"""Stage 3 (v0.6): Lightweight cross-year 2018 recovery (1% and 5% labeled 2018 adaptation)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_main_benchmark import _build_neural_architecture, _predict_probs_batched
from scripts.run_v06_stage0_reeval import _multiscale_cpgd
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.data.dataset import ParquetFlowDataset
from src.eval.calibration import calibrate_threshold
from src.eval.metrics import compute_coarse_probs, compute_evasion_metrics
from src.losses.hd_cat import HDCATLoss, hd_cat_step
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-year 2017 -> 2018 lightweight recovery (1% & 5%).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    cfg17 = yaml.safe_load((PROJECT_ROOT / "configs" / "cic2017.yaml").read_text(encoding="utf-8"))
    device = configure_runtime(max_threads=8)
    spec = load_fd_dag(PROJECT_ROOT / cfg17["dataset"]["fd_dag_config"])
    repair_op = build_repair_operator(spec, compile_cuda=True)

    pq17 = PROJECT_ROOT / cfg17["dataset"]["parquet_path"]
    splits17_dir = PROJECT_ROOT / cfg17["dataset"]["splits_dir"]
    meta17 = json.loads((splits17_dir / "split_metadata.json").read_text(encoding="utf-8"))
    splits17 = np.load(splits17_dir / "splits.npz")
    train_ds17 = ParquetFlowDataset(pq17, spec.feature_names, indices=splits17["train_idx"])
    norm = FixedAffineNorm.from_data(train_ds17.x, mode=str(cfg17["model"].get("norm_mode", "standard")))
    del train_ds17

    benign_idx = int(meta17["benign_label_id"])
    num_classes_2017 = int(meta17["num_classes"])
    tcfg = {**cfg17["model"], **cfg17["training"]}
    eval_bs = int(cfg17["runtime"].get("eval_batch_size", 4096))
    step_vec = float(tcfg.get("step_size_scale", 0.25)) * norm.scale.to(device)

    splits18_dir = PROJECT_ROOT / "data" / "splits" / "cic2018_eval"
    meta18 = json.loads((splits18_dir / "split_metadata.json").read_text(encoding="utf-8"))
    splits18 = np.load(splits18_dir / "splits.npz")
    table18 = pq.read_table(PROJECT_ROOT / "data" / "processed_parquet" / "cic2018_eval.parquet")
    x18_t = torch.from_numpy(
        np.column_stack([table18[col].to_numpy(zero_copy_only=False) for col in spec.feature_names]).astype(np.float32)
    )
    y_fine_18 = table18["fine_label_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    y_coarse_18 = table18["coarse_label_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    g18 = table18["group_id"].to_numpy(zero_copy_only=False).astype(np.int64)

    fine_to_coarse_2017 = {int(k): int(v) for k, v in meta18["fine_to_coarse_2017"].items()}
    coarse_to_rep_fine: dict[int, int] = {0: benign_idx}
    for f_id, c_id in sorted(fine_to_coarse_2017.items()):
        if c_id not in coarse_to_rep_fine:
            coarse_to_rep_fine[c_id] = f_id
    y_mapped_18 = np.array([coarse_to_rep_fine.get(int(c), benign_idx) for c in y_coarse_18], dtype=np.int64)

    # Disjoint group split: reserve 20% of test groups for adaptation pool, lock 80% for evaluation
    test_idx = splits18["test_idx"]
    cal_b_idx = splits18["cal_benign_idx"]
    strat_idx = splits18["stratified_mal_idx"]
    strat_groups = set(int(g) for g in np.unique(g18[strat_idx]))
    test_groups = sorted(set(int(g) for g in np.unique(g18[test_idx])) - strat_groups)

    rng = np.random.default_rng(2026)
    rng.shuffle(test_groups)
    n_adapt_g = max(1, int(0.20 * len(test_groups)))
    adapt_g_set = set(test_groups[:n_adapt_g])

    adapt_mask = np.array([int(g18[i]) in adapt_g_set for i in test_idx], dtype=bool)
    adapt_pool_idx = test_idx[adapt_mask]
    eval_test_idx = test_idx[~adapt_mask]

    # Separate 2018 calibration benign pool from eval_test_idx
    cal_x_18 = x18_t[cal_b_idx]
    eval_x = x18_t[eval_test_idx]
    eval_y_coarse = y_coarse_18[eval_test_idx]
    eval_y_fine = y_fine_18[eval_test_idx]
    eval_b_mask = eval_y_fine == benign_idx

    strat_x = x18_t[strat_idx]
    strat_y_fine = y_fine_18[strat_idx]
    pop_2018 = {int(k): int(v) for k, v in meta18["fine_pop_counts_raw"].items() if int(k) != 0}
    strat_pop = {int(c): pop_2018[int(c)] for c in np.unique(strat_y_fine)}

    ckpt_dir = PROJECT_ROOT / "results" / "checkpoints" / "main_cic2017"
    frac_results: dict[str, list[dict[str, float]]] = {"0pct_zeroshot_recal": [], "1pct_adapt": [], "5pct_adapt": []}

    for s in args.seeds:
        set_global_seed(s)
        base_mod = _build_neural_architecture("ProtoGuard", norm, spec, num_classes_2017, tcfg).to(device)
        base_mod.load_state_dict(torch.load(ckpt_dir / f"protoguard_seed{s}.pt", map_location=device, weights_only=True))

        for tag, frac in (("0pct_zeroshot_recal", 0.0), ("1pct_adapt", 0.01), ("5pct_adapt", 0.05)):
            mod = copy.deepcopy(base_mod).to(device)
            t0 = time.perf_counter()
            if frac > 0.0:
                n_take = max(256, int(round(frac * len(test_idx))))
                n_take = min(n_take, len(adapt_pool_idx))
                sel_idx = rng.choice(adapt_pool_idx, size=n_take, replace=False)
                ax = x18_t[sel_idx]
                ay = torch.from_numpy(y_mapped_18[sel_idx])
                counts = np.bincount(ay.numpy(), minlength=num_classes_2017)
                loss_fn = HDCATLoss(
                    benign_idx=benign_idx,
                    mal_class_counts=torch.from_numpy(counts),
                    tau_la=0.72,
                    eta=0.20,
                    lambda_fine=0.5,
                ).to(device)
                loader = DataLoader(TensorDataset(ax, ay), batch_size=min(512, len(ax)), shuffle=True)
                opt = torch.optim.AdamW(mod.parameters(), lr=args.lr, weight_decay=1e-4)
                for _ in range(args.epochs):
                    mod.train()
                    for xb, yb in loader:
                        xb = xb.to(device)
                        yb = yb.to(device)
                        opt.zero_grad(set_to_none=True)
                        loss, _ = hd_cat_step(
                            model=mod, x_phys=xb, y=yb, loss_fn=loss_fn, repair_op=repair_op,
                            step_size=step_vec, steps=5, alpha_in=0.1,
                        )
                        loss.backward()
                        opt.step()
            adapt_s = time.perf_counter() - t0
            mod.eval()

            cal_sc = 1.0 - _predict_probs_batched(mod, cal_x_18, device, eval_bs)[:, benign_idx]
            tau_18, _, _ = calibrate_threshold(cal_sc, target_fpr=0.001)

            eval_probs_16 = _predict_probs_batched(mod, eval_x, device, eval_bs)
            eval_sc = 1.0 - eval_probs_16[:, benign_idx]
            coarse_probs = compute_coarse_probs(eval_probs_16, fine_to_coarse_2017, num_coarse=8)
            coarse_f1 = float(f1_score(eval_y_coarse, np.argmax(coarse_probs, axis=1), average="macro"))
            fpr_18 = float((eval_sc[eval_b_mask] >= tau_18).mean())
            dr_18 = float((eval_sc[~eval_b_mask] >= tau_18).mean())

            strat_clean = 1.0 - _predict_probs_batched(mod, strat_x, device, eval_bs)[:, benign_idx]
            cpgd_adv = _multiscale_cpgd(mod, strat_x, repair_op, benign_idx, step_vec, device, eval_bs, s, steps=30)
            cpgd_m = compute_evasion_metrics(strat_y_fine, strat_clean, cpgd_adv, tau=tau_18, benign_idx=benign_idx, class_weights_pop=strat_pop)

            cpgd_cond_val = float(cpgd_m["ER_conditional"])
            rec = {
                "seed": s,
                "adapt_seconds": float(adapt_s),
                "test_fpr": fpr_18,
                "DR_clean": dr_18,
                "coarse_macro_f1": coarse_f1,
                "cpgd_er_all": float(cpgd_m["ER_all"]),
                "cpgd_er_cond": cpgd_cond_val if np.isfinite(cpgd_cond_val) else None,
            }
            frac_results[tag].append(rec)
            print(
                f"[2018 Recovery {tag:20s} s={s}] DR={dr_18*100:.2f}% FPR={fpr_18*100:.3f}% "
                f"CoarseF1={coarse_f1:.4f} CPGD_cond={cpgd_m['ER_conditional']*100:.2f}% ({adapt_s:.1f}s)",
                flush=True,
            )

    summary = {
        "dataset": "cic2018_disjoint_recovery",
        "seeds": args.seeds,
        "n_adapt_pool": int(len(adapt_pool_idx)),
        "n_eval_test": int(len(eval_test_idx)),
        "regimes": {
            tag: {
                k: {
                    "mean": (lambda vs: float(np.mean(vs)) if vs else None)([r[k] for r in recs if r[k] is not None and np.isfinite(r[k])]),
                    "std": (lambda vs: float(np.std(vs, ddof=1 if len(vs) > 1 else 0)) if vs else None)([r[k] for r in recs if r[k] is not None and np.isfinite(r[k])]),
                }
                for k in ("adapt_seconds", "test_fpr", "DR_clean", "coarse_macro_f1", "cpgd_er_all", "cpgd_er_cond")
            }
            for tag, recs in frac_results.items()
        },
    }
    out_p = PROJECT_ROOT / "results" / "logs" / "cross_year_2018_recovery.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved 2018 recovery results to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
