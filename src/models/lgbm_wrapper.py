"""LightGBM-Adv baseline: GBDT with worst-case feasible constrained adversarial retraining."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from lightgbm import LGBMClassifier


class LightGBMAdvClassifier:
    """Two-round LightGBM classifier augmented with worst-case C(x) malicious flows."""

    def __init__(self, num_classes: int, benign_idx: int) -> None:
        self.num_classes = int(num_classes)
        self.benign_idx = int(benign_idx)
        self.model: LGBMClassifier | None = None

    def _predict_raw(self, clf: LGBMClassifier, x_np: np.ndarray) -> np.ndarray:
        raw = clf.predict_proba(np.ascontiguousarray(x_np, dtype=np.float32))
        if raw.shape[1] == self.num_classes and np.array_equal(clf.classes_, np.arange(self.num_classes)):
            return raw.astype(np.float64, copy=False)
        out = np.zeros((x_np.shape[0], self.num_classes), dtype=np.float64)
        for col_j, cls_val in enumerate(clf.classes_):
            out[:, int(cls_val)] = raw[:, col_j]
        return out

    def predict_proba(self, x_phys: np.ndarray | torch.Tensor) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBMAdvClassifier must be fit or loaded before predict_proba")
        x_np = x_phys.detach().cpu().numpy() if isinstance(x_phys, torch.Tensor) else np.asarray(x_phys)
        return self._predict_raw(self.model, x_np)

    def malicious_score(self, x_phys: np.ndarray | torch.Tensor, benign_idx: int | None = None) -> np.ndarray:
        b_idx = self.benign_idx if benign_idx is None else int(benign_idx)
        probs = self.predict_proba(x_phys)
        return 1.0 - probs[:, b_idx]

    def fit(
        self,
        x_train_np: np.ndarray,
        y_train_np: np.ndarray,
        repair_op: Any,
        *,
        seed: int = 42,
        n_jobs: int = 8,
        adv_augment_max: int = 50_000,
        n_candidates: int = 4,
        batch_size: int = 4096,
    ) -> "LightGBMAdvClassifier":
        x_tr = np.ascontiguousarray(x_train_np, dtype=np.float32)
        y_tr = np.asarray(y_train_np, dtype=np.int64).reshape(-1)
        safe_jobs = min(max(1, int(n_jobs)), 8)

        safe_min_child = min(50, max(5, int(y_tr.shape[0]) // 20))
        clf_r0 = LGBMClassifier(
            objective="multiclass",
            num_class=self.num_classes,
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=safe_min_child,
            reg_lambda=5.0,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=safe_jobs,
            random_state=int(seed),
            verbose=-1,
        )
        clf_r0.fit(x_tr, y_tr)

        # Stratified malicious selection guaranteeing full minority representation
        rng = np.random.default_rng(seed)
        mal_pos = np.where(y_tr != self.benign_idx)[0]
        if mal_pos.shape[0] > 0 and adv_augment_max > 0:
            mal_classes = sorted(int(c) for c in np.unique(y_tr[mal_pos]))
            per_cls_cap = max(1, int(adv_augment_max) // max(1, len(mal_classes)))
            sel_parts: list[np.ndarray] = []
            leftover_parts: list[np.ndarray] = []
            for c_id in mal_classes:
                c_idx = mal_pos[y_tr[mal_pos] == c_id]
                rng.shuffle(c_idx)
                take = min(per_cls_cap, len(c_idx))
                sel_parts.append(c_idx[:take])
                if len(c_idx) > take:
                    leftover_parts.append(c_idx[take:])
            chosen = np.concatenate(sel_parts)
            if chosen.shape[0] < adv_augment_max and leftover_parts:
                pool = np.concatenate(leftover_parts)
                rng.shuffle(pool)
                need = min(int(adv_augment_max) - int(chosen.shape[0]), len(pool))
                chosen = np.concatenate([chosen, pool[:need]])
            chosen = np.sort(chosen)

            x_sel = x_tr[chosen]
            y_sel = y_tr[chosen]

            adv_chunks: list[np.ndarray] = []
            k_cand = max(1, int(n_candidates))
            gen_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            gen = torch.Generator(device=gen_device)
            gen.manual_seed(int(seed))

            for start in range(0, x_sel.shape[0], batch_size):
                xb_t = torch.from_numpy(x_sel[start : start + batch_size]).to(gen_device)
                bsz = xb_t.shape[0]
                with torch.no_grad():
                    lo_d, hi_d, _ = repair_op.feasible_delta_bounds(xb_t)
                    span = (hi_d - lo_d).clamp(min=0.0)
                    cand_list = []
                    for _ in range(k_cand):
                        r = torch.rand(xb_t.shape, generator=gen, device=gen_device, dtype=torch.float32)
                        delta = lo_d + r * span
                        cand_list.append(repair_op.repair(xb_t, delta))
                    cands_t = torch.stack(cand_list, dim=1).reshape(bsz * k_cand, xb_t.shape[1])
                cands_np = cands_t.cpu().numpy()
                probs_flat = self._predict_raw(clf_r0, cands_np)
                s_mal = (1.0 - probs_flat[:, self.benign_idx]).reshape(bsz, k_cand)
                best_k = np.argmin(s_mal, axis=1)
                cands_3d = cands_np.reshape(bsz, k_cand, xb_t.shape[1])
                adv_chunks.append(cands_3d[np.arange(bsz), best_k, :])

            x_adv = np.concatenate(adv_chunks, axis=0).astype(np.float32)
            x_aug = np.vstack([x_tr, x_adv])
            y_aug = np.concatenate([y_tr, y_sel])
        else:
            x_aug = x_tr
            y_aug = y_tr

        clf_r1 = LGBMClassifier(
            objective="multiclass",
            num_class=self.num_classes,
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=safe_min_child,
            reg_lambda=5.0,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=safe_jobs,
            random_state=int(seed) + 1000,
            verbose=-1,
        )
        clf_r1.fit(x_aug, y_aug)
        self.model = clf_r1
        return self

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"num_classes": self.num_classes, "benign_idx": self.benign_idx, "model": self.model},
            out,
        )

    @classmethod
    def load(cls, path: str | Path) -> "LightGBMAdvClassifier":
        payload = joblib.load(path)
        obj = cls(num_classes=int(payload["num_classes"]), benign_idx=int(payload["benign_idx"]))
        obj.model = payload["model"]
        return obj
