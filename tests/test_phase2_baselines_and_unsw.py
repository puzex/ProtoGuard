"""Unit tests for Phase 2 baselines (DAE, CFA, LightGBM-Adv) and UNSW-NB15 pipeline."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.attacks.c_pgd import DirectionAwareCPGD
from src.attacks.tb_adapter import run_caa_attack, run_moeva2_attack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import build_repair_operator
from src.constraints.unsw_repair import UNSWConstraintRepairOperator
from src.data.dataset import ParquetFlowDataset, create_dataloader
from src.losses.cfa import CFAClassState, EMAWeightAverager, cfa_loss
from src.models.backbones import ResNet1D
from src.models.dae import DAENIDSClassifier, DenoisingAutoencoder, pretrain_dae
from src.models.lgbm_wrapper import LightGBMAdvClassifier
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPhase2BaselinesAndUNSW(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_runtime(max_threads=4)
        cls.unsw_spec = load_fd_dag(PROJECT_ROOT / "configs" / "fd_dag_unsw.yaml")
        cls.unsw_rep = build_repair_operator(cls.unsw_spec, compile_cuda=False)

    def _make_synthetic_unsw(self, n: int = 32, seed: int = 42) -> tuple[torch.Tensor, np.ndarray]:
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({col: np.zeros(n, dtype=np.float32) for col in self.unsw_spec.feature_names})
        df["proto_id"] = 1.0
        df["service_id"] = 2.0
        df["state_id"] = 1.0
        sp = rng.integers(2, 12, size=n).astype(np.float64)
        dp = rng.integers(1, 10, size=n).astype(np.float64)
        sb = sp * rng.integers(40, 200, size=n)
        db = dp * rng.integers(40, 200, size=n)
        dur = rng.uniform(0.01, 2.0, size=n)
        df["spkts"] = sp
        df["dpkts"] = dp
        df["sbytes"] = sb
        df["dbytes"] = db
        df["dur"] = dur
        df["sloss"] = np.minimum(1.0, sp - 1.0)
        df["dloss"] = 0.0
        df["sinpkt"] = (dur * 1000.0) / np.maximum(sp - 1.0, 1.0) * 0.5
        df["sjit"] = 1.0
        df["smean"] = np.floor(sb / sp)
        df["dmean"] = np.floor(db / dp)
        df["rate"] = (sp + dp - 1.0) / dur
        df["sload"] = sb * (sp - 1.0) / sp * 8.0 / dur
        df["dload"] = db * np.maximum(dp - 1.0, 0.0) / np.maximum(dp, 1.0) * 8.0 / dur
        df["synack"] = 0.001
        df["ackdat"] = 0.002
        df["tcprtt"] = 0.003
        x = torch.from_numpy(df.to_numpy(dtype=np.float32))
        y = np.array([i % 3 for i in range(n)], dtype=np.int64)
        return x, y

    def test_dae_pretrain_and_end_to_end_gradient_flow(self) -> None:
        set_global_seed(42)
        x, y = self._make_synthetic_unsw(32)
        norm = FixedAffineNorm.from_data(x, mode="standard")
        backbone = ResNet1D(norm=norm, in_dim=42, num_classes=3, hidden_dim=32, num_blocks=2)
        dae = DenoisingAutoencoder(in_dim=42, hidden_dim=32, latent_dim=16)

        ds = torch.utils.data.TensorDataset(x, torch.from_numpy(y))
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True)
        mse = pretrain_dae(dae, norm, loader, torch.device("cpu"), epochs=2)
        self.assertTrue(np.isfinite(mse))
        self.assertTrue(all(not p.requires_grad for p in dae.parameters()))

        model = DAENIDSClassifier(dae=dae, backbone=backbone).eval()
        x_in = x[:4].clone().requires_grad_(True)
        logits = model(x_in)
        logits.sum().backward()
        self.assertIsNotNone(x_in.grad)
        self.assertGreater(float(x_in.grad.abs().sum().item()), 0.0)

        cpgd = DirectionAwareCPGD(
            model=model,
            repair_op=self.unsw_rep,
            benign_idx=0,
            steps=3,
            step_size=0.25 * norm.scale,
            seed=42,
        )
        x_adv = cpgd.attack(x[1:5])
        self.assertEqual(x_adv.shape, (4, 42))
        self.assertTrue(torch.isfinite(x_adv).all())

    def test_cfa_loss_and_ema_averager(self) -> None:
        set_global_seed(7)
        x, y_np = self._make_synthetic_unsw(32)
        y = torch.from_numpy(y_np)
        norm = FixedAffineNorm.from_data(x, mode="standard")
        model = ResNet1D(norm=norm, in_dim=42, num_classes=3, hidden_dim=32, num_blocks=2)
        ema = EMAWeightAverager(model, decay=0.9)
        counts = np.bincount(y_np, minlength=3)
        state = CFAClassState(num_classes=3, class_counts=counts)

        model.train()
        loss, metrics = cfa_loss(model, x, y, scale=norm.scale, cfa_state=state, steps=3, beta=1.0)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("loss_rob", metrics)
        loss.backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

        norm_center_before = model.norm.center.clone()
        ema.update(model)
        ema.apply_to(model)
        torch.testing.assert_close(model.norm.center, norm_center_before)

    def test_lgbm_adv_fit_and_moeva2(self) -> None:
        set_global_seed(13)
        x, y_np = self._make_synthetic_unsw(60)
        x_np = x.numpy()
        clf = LightGBMAdvClassifier(num_classes=3, benign_idx=0).fit(
            x_np,
            y_np,
            repair_op=self.unsw_rep,
            seed=42,
            n_jobs=2,
            adv_augment_max=20,
            n_candidates=2,
        )
        probs = clf.predict_proba(x_np[:8])
        self.assertEqual(probs.shape, (8, 3))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        scores = clf.malicious_score(x_np[:8])
        self.assertEqual(scores.shape, (8,))

        x_adv, elapsed = run_moeva2_attack(
            model=clf,
            x_mal_phys=x_np[y_np != 0][:4],
            repair_op=self.unsw_rep,
            spec=self.unsw_spec,
            benign_idx=0,
            tau=0.5,
            x_ref=x_np,
            n_gen=2,
            n_pop=4,
            n_offsprings=4,
            n_jobs=1,
            seed=42,
        )
        self.assertEqual(x_adv.shape, (4, 42))
        self.assertGreaterEqual(elapsed, 0.0)
        sat = self.unsw_rep.check_satisfaction(pd.DataFrame(x_adv, columns=list(self.unsw_spec.feature_names)))
        self.assertAlmostEqual(sat["overall_all_rules_pass_rate"], 1.0, places=6)

    def test_unsw_repair_bounds_compile_and_caa(self) -> None:
        set_global_seed(99)
        self.assertIsInstance(self.unsw_rep, UNSWConstraintRepairOperator)
        x, y_np = self._make_synthetic_unsw(16)
        df_clean = pd.DataFrame(x.numpy(), columns=list(self.unsw_spec.feature_names))
        sat_clean = self.unsw_rep.check_satisfaction(df_clean)
        self.assertAlmostEqual(sat_clean["overall_all_rules_pass_rate"], 1.0, places=6)

        lo, hi, min_step = self.unsw_rep.feasible_delta_bounds(x)
        self.assertTrue(torch.all(lo <= 0.0))
        self.assertTrue(torch.all(hi >= 0.0))
        self.assertTrue(torch.all(min_step >= 0.0))
        zero_cols = self.unsw_spec.frozen_indices() + self.unsw_spec.indices(self.unsw_spec.deterministic_dep)
        self.assertTrue(torch.all(lo[:, zero_cols] == 0.0))
        self.assertTrue(torch.all(hi[:, zero_cols] == 0.0))

        delta = ((torch.rand_like(x) * 2.0 - 0.5) * 200.0).detach().requires_grad_(True)
        x_rep = self.unsw_rep.repair(x, delta)
        self.assertTrue(torch.isfinite(x_rep).all())
        x_rep.sum().backward()
        self.assertIsNotNone(delta.grad)
        self.assertTrue(torch.isfinite(delta.grad).all())

        sat_rep = self.unsw_rep.check_satisfaction(
            pd.DataFrame(x_rep.detach().numpy(), columns=list(self.unsw_spec.feature_names))
        )
        self.assertAlmostEqual(sat_rep["overall_all_rules_pass_rate"], 1.0, places=6)

        if torch.cuda.is_available():
            dev = torch.device("cuda")
            rep_c = build_repair_operator(self.unsw_spec, compile_cuda=True)
            xc = x.to(dev)
            dc = delta.detach().to(dev)
            xc_rep = rep_c.repair(xc, dc)
            torch.testing.assert_close(xc_rep.cpu(), x_rep.detach(), atol=1e-4, rtol=1e-4)

        norm = FixedAffineNorm.from_data(x, mode="standard")
        model = ResNet1D(norm=norm, in_dim=42, num_classes=3, hidden_dim=32, num_blocks=2).eval()
        x_caa, _ = run_caa_attack(
            model=model,
            x_mal_phys=x[:4],
            repair_op=self.unsw_rep,
            spec=self.unsw_spec,
            benign_idx=0,
            tau=0.5,
            x_ref=x.numpy(),
            eps=0.5,
            steps=3,
            n_gen=2,
            n_offsprings=4,
            n_jobs=1,
            seed=42,
        )
        self.assertEqual(x_caa.shape, (4, 42))
        sat_caa = self.unsw_rep.check_satisfaction(
            pd.DataFrame(x_caa, columns=list(self.unsw_spec.feature_names))
        )
        self.assertAlmostEqual(sat_caa["overall_all_rules_pass_rate"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
