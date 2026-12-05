"""Structured white-box constrained tree threshold attack for GBDT / LightGBM-Adv within C_FD_DAG(x)."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from src.constraints.fd_dag import FDDAGSpec
from src.constraints.repair import ConstraintRepairOperator
from src.models.lgbm_wrapper import LightGBMAdvClassifier


def _extract_tree_thresholds(lgbm_clf: LightGBMAdvClassifier) -> dict[int, np.ndarray]:
    """Dump all split thresholds per feature index from trained LightGBM booster, ordered by gain."""
    if lgbm_clf.model is None:
        raise RuntimeError("LightGBMAdvClassifier must be fit before extracting thresholds.")
    dump = lgbm_clf.model.booster_.dump_model()
    gain_by_feat_thr: dict[int, dict[float, float]] = defaultdict(lambda: defaultdict(float))

    def _walk(node: dict[str, Any]) -> None:
        if "split_feature" in node and "threshold" in node:
            try:
                f_idx = int(node["split_feature"])
                thr = float(node["threshold"])
                gain = float(node.get("split_gain", 1.0))
                gain_by_feat_thr[f_idx][thr] += max(gain, 1e-6)
            except (TypeError, ValueError):
                pass
        if "left_child" in node:
            _walk(node["left_child"])
        if "right_child" in node:
            _walk(node["right_child"])

    for tree in dump.get("tree_info", []):
        if "tree_structure" in tree:
            _walk(tree["tree_structure"])

    out: dict[int, np.ndarray] = {}
    for f_idx, thr_map in gain_by_feat_thr.items():
        # Sort by descending split gain so top-K thresholds are always tried first
        ordered = sorted(thr_map.items(), key=lambda kv: kv[1], reverse=True)
        out[f_idx] = np.array([kv[0] for kv in ordered], dtype=np.float32)
    return out


class TreeThresholdConstrainedAttack:
    """White-box split-threshold beam/coordinate search inside C_FD_DAG(x) for LightGBM."""

    def __init__(
        self,
        lgbm_clf: LightGBMAdvClassifier,
        repair_op: ConstraintRepairOperator,
        spec: FDDAGSpec,
        benign_idx: int,
        budget_cfg: dict[str, Any] | None = None,
        *,
        max_passes: int = 3,
        max_thrs_per_feat: int = 6,
        n_joint_jumps: int = 30,
        max_rounds: int | None = None,
        seed: int = 42,
    ) -> None:
        self.lgbm_clf = lgbm_clf
        self.repair_op = repair_op
        self.spec = spec
        self.benign_idx = int(benign_idx)
        self.budget_cfg = budget_cfg
        self.max_passes = int(max_passes) if max_rounds is None else max(2, int(max_rounds) // 4)
        self.max_thrs_per_feat = int(max_thrs_per_feat)
        self.n_joint_jumps = int(n_joint_jumps)
        self.seed = int(seed)

        self.thr_by_feat = _extract_tree_thresholds(lgbm_clf)
        imm_or_env = set(spec.immutable) | set(spec.env)
        # Prioritize primary mutable action features + deterministic deps
        self.mutable_indices = [
            i
            for i, name in enumerate(spec.feature_names)
            if name not in imm_or_env and i in self.thr_by_feat
        ]
        # Rank mutable features by total threshold count / importance
        self.mutable_indices.sort(key=lambda j: len(self.thr_by_feat[j]), reverse=True)

    def attack(self, x_mal_phys: np.ndarray | torch.Tensor) -> tuple[np.ndarray, float]:
        """Run white-box threshold-crossing search within FD-DAG bounds, returning (x_adv, elapsed_s)."""
        x_np = (
            x_mal_phys.detach().cpu().numpy()
            if isinstance(x_mal_phys, torch.Tensor)
            else np.asarray(x_mal_phys)
        )
        x_np = np.ascontiguousarray(x_np, dtype=np.float32)
        n_samples, n_feats = x_np.shape
        if n_samples == 0:
            return x_np.copy(), 0.0

        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        x_orig_t = torch.from_numpy(x_np)
        with torch.no_grad():
            lo_d_t, hi_d_t, _ = self.repair_op.feasible_delta_bounds(x_orig_t, self.budget_cfg)
            best_x_t = self.repair_op.repair(x_orig_t, torch.zeros_like(x_orig_t), self.budget_cfg)
        lo_d = lo_d_t.numpy()
        hi_d = hi_d_t.numpy()
        best_x = best_x_t.numpy()
        best_sc = 1.0 - self.lgbm_clf.predict_proba(best_x)[:, self.benign_idx]

        # Precompute per-feature reachable threshold targets (top-K by gain + bounds)
        per_sample_feat_cands: list[dict[int, list[float]]] = [{} for _ in range(n_samples)]
        for i in range(n_samples):
            fmap: dict[int, list[float]] = {}
            for j in self.mutable_indices:
                lo_v = float(x_np[i, j] + lo_d[i, j])
                hi_v = float(x_np[i, j] + hi_d[i, j])
                if hi_v <= lo_v + 1e-9:
                    continue
                thrs = self.thr_by_feat[j]
                reach = thrs[(thrs >= lo_v - 1e-4) & (thrs <= hi_v + 1e-4)]
                vals: list[float] = []
                if reach.size > 0:
                    for thr in reach[: self.max_thrs_per_feat]:
                        vals.append(float(np.clip(thr + 1e-3, lo_v, hi_v)))
                        vals.append(float(np.clip(thr - 1e-3, lo_v, hi_v)))
                vals.extend([hi_v, lo_v])
                # Deduplicate preserving order
                dedup: list[float] = []
                for v in vals:
                    if not any(abs(v - u) < 1e-7 for u in dedup):
                        dedup.append(v)
                fmap[j] = dedup
            per_sample_feat_cands[i] = fmap

        def _eval_and_update(cand_batch: np.ndarray) -> None:
            nonlocal best_x, best_sc
            with torch.no_grad():
                rep_t = self.repair_op.repair(
                    x_orig_t, torch.from_numpy(cand_batch) - x_orig_t, self.budget_cfg
                )
            rep_np = rep_t.numpy()
            sc_cand = 1.0 - self.lgbm_clf.predict_proba(rep_np)[:, self.benign_idx]
            better = sc_cand < best_sc
            if better.any():
                best_sc[better] = sc_cand[better]
                best_x[better] = rep_np[better]

        # Phase 1: Full greedy coordinate sweeps across ALL mutable features
        for _ in range(self.max_passes):
            prev_best = best_sc.copy()
            for j in self.mutable_indices:
                max_k = max((len(per_sample_feat_cands[i].get(j, ())) for i in range(n_samples)), default=0)
                if max_k == 0:
                    continue
                for k in range(max_k):
                    cand_batch = best_x.copy()
                    any_mod = False
                    for i in range(n_samples):
                        vals = per_sample_feat_cands[i].get(j)
                        if vals and k < len(vals):
                            cand_batch[i, j] = vals[k]
                            any_mod = True
                    if any_mod:
                        _eval_and_update(cand_batch)
            if np.allclose(prev_best, best_sc, atol=1e-7):
                break

        # Phase 2: Multi-feature joint threshold jumps (2-4 mutable features simultaneously)
        active_feats_per_sample = [list(fmap.keys()) for fmap in per_sample_feat_cands]
        for _ in range(self.n_joint_jumps):
            cand_batch = best_x.copy()
            any_mod = False
            for i in range(n_samples):
                afeats = active_feats_per_sample[i]
                if len(afeats) < 2:
                    continue
                k_jump = int(min(len(afeats), rng.integers(2, 5)))
                chosen = rng.choice(afeats, size=k_jump, replace=False)
                for j_c in chosen:
                    vals = per_sample_feat_cands[i][int(j_c)]
                    cand_batch[i, int(j_c)] = vals[int(rng.integers(0, len(vals)))]
                any_mod = True
            if any_mod:
                _eval_and_update(cand_batch)

        return np.ascontiguousarray(best_x, dtype=np.float32), float(time.perf_counter() - t0)
