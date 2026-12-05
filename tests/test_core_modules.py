"""Unit tests for Phase 1 Handoff-1 core modules."""

from __future__ import annotations

import math
import os
import unittest

import numpy as np
import torch
import torch.nn as nn

from src.attacks.c_pgd import DirectionAwareCPGD
from src.eval.calibration import (
    calibrate_threshold,
    calibrate_threshold_for_target_dr,
    cluster_bootstrap_fpr_ci,
    exact_binomial_ci,
)
from src.eval.metrics import (
    compute_coarse_probs,
    compute_evasion_metrics,
    compute_minority_recall,
    compute_union_evasion,
)
from src.eval.stats import holm_bonferroni_adjust, paired_wilcoxon_report
from src.losses.ac_trades import (
    ac_trades_loss,
    compute_beta_weights,
    compute_class_weights,
    compute_malicious_score_from_logits,
    compute_u_margin,
)
from src.losses.hd_cat import HDCATEMA, HDCATLoss, hd_cat_step
from src.models.backbones import FTTransformer, MLP, ResNet1D, build_model
from src.models.norm import FixedAffineNorm
from src.utils import assert_fp32, configure_runtime, set_global_seed


class _DummyRepairOperator:
    """Simple differentiable repair operator for Handoff-1 unit tests:
    cols 0..1 immutable, cols 2..3 non-negative real bounded by [0, 5], col 4 non-negative int STE.
    """

    def __init__(self, imm_cols: tuple[int, ...] = (0, 1)) -> None:
        self.imm_cols = imm_cols

    def repair(
        self,
        x_orig: torch.Tensor,
        delta: torch.Tensor,
        budget_cfg: dict | None = None,
    ) -> torch.Tensor:
        max_delta = 5.0 if budget_cfg is None else float(budget_cfg.get("max_delta", 5.0))
        d = delta.clone()
        for col in self.imm_cols:
            d[:, col] = 0.0
        # Non-negative bounded delta on mutable cols
        mut_cols = [i for i in range(x_orig.shape[1]) if i not in self.imm_cols]
        if mut_cols:
            d_mut = torch.clamp(d[:, mut_cols], min=0.0, max=max_delta)
            # STE rounding on the last mutable column if present
            last_idx = len(mut_cols) - 1
            d_last = d_mut[:, last_idx]
            d_last_ste = d_last + (torch.round(d_last) - d_last).detach()
            d_mut = torch.cat(
                [d_mut[:, :last_idx], d_last_ste.unsqueeze(-1)],
                dim=-1,
            )
            d[:, mut_cols] = d_mut
        return x_orig + d


class TestCoreModules(unittest.TestCase):
    def test_utils_runtime_and_fp32(self) -> None:
        set_global_seed(123, deterministic=True)
        prev_omp = os.environ.get("OMP_NUM_THREADS")
        try:
            os.environ["OMP_NUM_THREADS"] = "1"
            device = configure_runtime(max_threads=12)
            self.assertIn(device.type, ("cpu", "cuda"))
            self.assertEqual(torch.get_default_dtype(), torch.float32)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")
            self.assertEqual(os.environ["MKL_NUM_THREADS"], "10")
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
        finally:
            if prev_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = prev_omp

        t_ok = torch.tensor([1.0, 2.0], dtype=torch.float32)
        assert_fp32(t_ok)
        with self.assertRaises(TypeError):
            assert_fp32(torch.tensor([1.0], dtype=torch.float64))
        with self.assertRaises(ValueError):
            assert_fp32(torch.tensor([float("nan")], dtype=torch.float32))

    def test_fixed_affine_norm_and_backbones(self) -> None:
        x_train = np.array(
            [
                [10.0, 5.0, 1.0e6, 0.0],
                [20.0, 5.0, 1.0e6 + 2.0, 2.0],
                [30.0, 5.0, 1.0e6 + 4.0, 4.0],
            ],
            dtype=np.float32,
        )
        for mode in ("robust", "standard"):
            norm = FixedAffineNorm.from_data(x_train, mode=mode)
            self.assertEqual(list(norm.parameters()), [])
            # Column 1 is constant -> scale must be guarded to 1.0
            self.assertAlmostEqual(float(norm.scale[1].item()), 1.0, places=6)
            x_t = torch.from_numpy(x_train)
            out = norm(x_t)
            self.assertEqual(out.dtype, torch.float32)
            self.assertTrue(torch.isfinite(out).all())
            with self.assertRaises(TypeError):
                norm(x_t.double())

        norm = FixedAffineNorm.from_data(x_train, mode="robust")
        for arch, cls in (
            ("resnet1d", ResNet1D),
            ("mlp", MLP),
            ("ft_transformer", FTTransformer),
        ):
            model = build_model(arch, norm=norm, in_dim=4, num_classes=4)
            model.eval()
            self.assertIsInstance(model, cls)
            x_t = torch.from_numpy(x_train)
            logits = model(x_t)
            probs = model.predict_proba(x_t)
            s_mal = model.malicious_score(x_t, benign_idx=0)
            self.assertEqual(logits.shape, (3, 4))
            self.assertEqual(logits.dtype, torch.float32)
            torch.testing.assert_close(s_mal, 1.0 - probs[:, 0], atol=1e-5, rtol=1e-5)

    def test_extreme_logits_stability(self) -> None:
        logits = torch.tensor(
            [
                [100.0, -100.0, -100.0],
                [-100.0, 100.0, -100.0],
                [100.0, 100.0, 99.0],
            ],
            dtype=torch.float32,
        )
        u = compute_u_margin(logits, benign_idx=0)
        s_mal = compute_malicious_score_from_logits(logits, benign_idx=0)
        h = torch.nn.functional.softplus(u)
        self.assertTrue(torch.isfinite(u).all())
        self.assertTrue(torch.isfinite(s_mal).all())
        self.assertTrue(torch.isfinite(h).all())
        self.assertTrue((h >= 0.0).all())

    def test_weight_conservation_and_beta_weights(self) -> None:
        counts = np.array([10000, 5000, 500, 10, 0], dtype=np.int64)
        benign_idx = 0
        for gamma in (0.0, 0.9, 0.9999):
            w = compute_class_weights(counts, benign_idx=benign_idx, gamma=gamma)
            self.assertEqual(w.dtype, torch.float32)
            self.assertAlmostEqual(float(w[benign_idx].item()), 1.0, places=6)
            self.assertAlmostEqual(float(w[4].item()), 0.0, places=6)
            n_m = float(counts[1:].sum())
            weighted_sum = float(np.sum(counts[1:] * w.numpy()[1:]))
            self.assertAlmostEqual(weighted_sum / n_m, 1.0, places=5)

        betas = compute_beta_weights(counts, benign_idx=0, beta0=1.0, eta=0.5, beta_min=0.5, beta_max=3.0)
        self.assertAlmostEqual(float(betas[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(betas[4].item()), 0.0, places=6)
        self.assertTrue(torch.all((betas[1:4] >= 0.5) & (betas[1:4] <= 3.0)))
        self.assertGreater(float(betas[3].item()), float(betas[1].item()))

    def test_ac_trades_loss_stability_and_unidirectional(self) -> None:
        set_global_seed(7)
        x = torch.rand(16, 5, dtype=torch.float32) * 10.0
        y = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
        norm = FixedAffineNorm.from_data(x, mode="standard")
        model = ResNet1D(norm=norm, in_dim=5, num_classes=4, hidden_dim=32, num_blocks=2)
        repair_op = _DummyRepairOperator()

        counts = np.array([6, 4, 4, 2], dtype=np.int64)
        w = compute_class_weights(counts, benign_idx=0, gamma=0.99)
        beta = compute_beta_weights(counts, benign_idx=0, beta0=1.0, eta=0.5, beta_min=0.5, beta_max=2.0)

        model.train()
        loss, metrics = ac_trades_loss(
            model=model,
            x_phys=x,
            y=y,
            benign_idx=0,
            w_class=w,
            beta_class=beta,
            repair_op=repair_op,
            k1=1.0,
            k2=1.0,
            steps=5,
            step_size=0.5,
        )
        self.assertTrue(model.training)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.item()), 0.0)
        self.assertGreaterEqual(metrics["loss_rob"], 0.0)

        loss.backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

        # Benign-only batch in unidirectional mode must produce loss_rob == 0.0
        x_b = x[:4]
        y_b = torch.zeros(4, dtype=torch.long)
        model.zero_grad()
        loss_b, metrics_b = ac_trades_loss(
            model=model,
            x_phys=x_b,
            y=y_b,
            benign_idx=0,
            w_class=w,
            beta_class=beta,
            repair_op=repair_op,
            k1=1.0,
            k2=1.0,
            steps=5,
            step_size=0.5,
        )
        self.assertEqual(metrics_b["loss_rob"], 0.0)
        self.assertTrue(torch.isfinite(loss_b))

        # Extreme logits scaling test (biasing benign logit to +100)
        with torch.no_grad():
            model.classifier.bias.copy_(torch.tensor([100.0, -100.0, -100.0, -100.0]))
        model.zero_grad()
        loss_ext, _ = ac_trades_loss(
            model=model,
            x_phys=x,
            y=y,
            benign_idx=0,
            w_class=w,
            beta_class=beta,
            repair_op=repair_op,
            k1=1.0,
            k2=1.0,
            steps=3,
            step_size=0.5,
        )
        self.assertTrue(torch.isfinite(loss_ext))
        loss_ext.backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_calibration_and_binomial_ci(self) -> None:
        scores = np.array([0.05, 0.10, 0.10, 0.25, 0.40, 0.80, 0.90, 0.95], dtype=np.float64)
        tau, fp, n_b = calibrate_threshold(scores, target_fpr=0.25)
        self.assertEqual(n_b, 8)
        self.assertLessEqual(fp / n_b, 0.25)
        self.assertAlmostEqual(tau, 0.90, places=6)
        self.assertEqual(fp, 2)

        tau_zero, fp_zero, _ = calibrate_threshold(scores, target_fpr=0.0)
        self.assertEqual(fp_zero, 0)
        self.assertGreater(tau_zero, 0.95)

        ci_3000 = exact_binomial_ci(fp_count=0, n_benign=3000, confidence=0.95)
        self.assertLess(ci_3000["one_sided_upper"], 0.001)

        ci_nonzero = exact_binomial_ci(fp_count=3, n_benign=3000, confidence=0.95)
        self.assertGreater(ci_nonzero["ci_high"], ci_nonzero["fpr"])
        self.assertLess(ci_nonzero["ci_low"], ci_nonzero["fpr"])

        groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        c_ci = cluster_bootstrap_fpr_ci(scores, groups, tau=0.85, n_boot=200, seed=1)
        self.assertEqual(c_ci["n_groups"], 4.0)
        self.assertLessEqual(c_ci["ci_low"], c_ci["ci_high"])

        tau_dr, d_cnt, n_mal = calibrate_threshold_for_target_dr(scores, target_dr=0.5)
        self.assertEqual(n_mal, 8)
        self.assertGreaterEqual(d_cnt / n_mal, 0.5)
        self.assertAlmostEqual(tau_dr, 0.40, places=6)

    def test_metrics_union_and_coarse_probs(self) -> None:
        y_true = np.array([0, 1, 1, 2, 2, 2], dtype=np.int64)
        sc_clean = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3], dtype=np.float64)
        sc_adv1 = np.array([0.1, 0.4, 0.2, 0.9, 0.4, 0.3], dtype=np.float64)
        sc_adv2 = np.array([0.1, 0.9, 0.2, 0.4, 0.8, 0.3], dtype=np.float64)

        m1 = compute_evasion_metrics(
            y_true, sc_clean, sc_adv1, tau=0.5, benign_idx=0, class_weights_pop={1: 100, 2: 900}
        )
        # N=5, D=3 (idx 1,3,4), H=2 (idx 1,4)
        self.assertEqual(m1["N"], 5.0)
        self.assertEqual(m1["D"], 3.0)
        self.assertEqual(m1["H"], 2.0)
        self.assertAlmostEqual(m1["DR_clean"], 3.0 / 5.0)
        self.assertAlmostEqual(m1["ER_conditional"], 2.0 / 3.0)
        self.assertAlmostEqual(m1["ER_all"], 4.0 / 5.0)
        # Pop-weighted: cls1 DR=0.5, cls2 DR=2/3 -> (100*0.5 + 900*(2/3))/1000 = 0.65
        self.assertAlmostEqual(m1["DR_clean_micro_pop"], 0.65, places=6)

        # D == 0 -> ER_conditional is NaN
        m_zero_d = compute_evasion_metrics(y_true, sc_clean, sc_adv1, tau=0.99, benign_idx=0)
        self.assertTrue(math.isnan(m_zero_d["ER_conditional"]))

        union = compute_union_evasion(
            y_true, sc_clean, {"caa": sc_adv1, "cpgd": sc_adv2}, tau=0.5, benign_idx=0
        )
        # All 3 detected samples evade in at least one attack -> H=3, ER_all=1.0
        self.assertEqual(union["H"], 3.0)
        self.assertAlmostEqual(union["ER_all"], 1.0)

        probs = np.array(
            [
                [0.10, 0.40, 0.30, 0.20],  # coarse 1 = 0.70, coarse 2 = 0.20
                [0.05, 0.34, 0.33, 0.28],  # fine argmax is 1 (group 1), coarse sum 1+2=0.67 > 0.28
                [0.05, 0.25, 0.30, 0.40],  # coarse 1 = 0.55 > coarse 2 = 0.40 even though fine max=3!
            ],
            dtype=np.float64,
        )
        coarse = compute_coarse_probs(probs, {0: 0, 1: 1, 2: 1, 3: 2}, num_coarse=3)
        np.testing.assert_allclose(coarse[2], [0.05, 0.55, 0.40])

        min_rec = compute_minority_recall(
            y_true=np.array([0, 2, 2, 3]),
            probs=np.array(
                [
                    [0.9, 0.05, 0.03, 0.02],
                    [0.1, 0.5, 0.3, 0.1],   # alert ok (0.9>=0.5), fine pred=1 != 2
                    [0.1, 0.1, 0.7, 0.1],   # alert ok, fine pred=2 == 2
                    [0.8, 0.05, 0.05, 0.1], # missed alert (0.2<0.5)
                ]
            ),
            tau=0.5,
            benign_idx=0,
            minority_classes=[2, 3],
        )
        self.assertAlmostEqual(min_rec["class_2_alert_recall"], 1.0)
        self.assertAlmostEqual(min_rec["class_2_fine_recall"], 0.5)
        self.assertAlmostEqual(min_rec["class_3_alert_recall"], 0.0)
        self.assertAlmostEqual(min_rec["minority_alert_recall"], 0.5)
        self.assertAlmostEqual(min_rec["minority_fine_recall"], 0.25)

    def test_stats_wilcoxon_and_holm(self) -> None:
        rep5 = paired_wilcoxon_report([0.5, 0.4, 0.45, 0.42, 0.48], [0.2, 0.1, 0.15, 0.12, 0.18])
        self.assertFalse(rep5["wilcoxon_tested"])
        self.assertIsNone(rep5["p_value"])

        rep8 = paired_wilcoxon_report(
            [0.50, 0.48, 0.52, 0.47, 0.49, 0.51, 0.46, 0.53],
            [0.20, 0.22, 0.21, 0.19, 0.23, 0.20, 0.18, 0.24],
        )
        self.assertTrue(rep8["wilcoxon_tested"])
        self.assertAlmostEqual(rep8["p_value"], 2.0 / (2.0**8), places=7)

        adj = holm_bonferroni_adjust([0.0078125, None, 0.03, 0.02])
        self.assertIsNone(adj[1])
        self.assertAlmostEqual(adj[0], 0.0078125 * 3, places=7)
        self.assertAlmostEqual(adj[3], 0.02 * 2, places=7)
        self.assertAlmostEqual(adj[2], 0.04, places=7)  # max(0.04, 0.03 * 1)

    def test_direction_aware_cpgd(self) -> None:
        set_global_seed(99)
        x = torch.tensor(
            [
                [1.0, 2.0, 0.5, 0.5, 1.0],
                [3.0, 4.0, 1.0, 1.0, 2.0],
            ],
            dtype=torch.float32,
        )
        norm = FixedAffineNorm(torch.zeros(5), torch.ones(5))

        class _LinearNIDS(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = norm
                # Increasing mutable cols 2,3,4 increases benign logit (col 0) and lowers mal logit (col 1)
                self.lin = nn.Linear(5, 2)
                with torch.no_grad():
                    self.lin.weight.copy_(
                        torch.tensor(
                            [
                                [0.0, 0.0, 2.0, 2.0, 2.0],
                                [0.0, 0.0, -2.0, -2.0, -2.0],
                            ]
                        )
                    )
                    self.lin.bias.copy_(torch.tensor([-5.0, 5.0]))

            def forward(self, x_phys: torch.Tensor) -> torch.Tensor:
                return self.lin(self.norm(x_phys))

        model = _LinearNIDS()
        repair_op = _DummyRepairOperator(imm_cols=(0, 1))
        atk = DirectionAwareCPGD(
            model=model,
            repair_op=repair_op,
            benign_idx=0,
            steps=10,
            step_size=0.5,
            n_restarts=2,
            objective="margin",
            seed=42,
        )
        with torch.no_grad():
            s_before = compute_malicious_score_from_logits(model(x), benign_idx=0)
        x_adv, trace = atk.attack(x, tau=0.5, return_trace=True)
        with torch.no_grad():
            s_after = compute_malicious_score_from_logits(model(x_adv), benign_idx=0)

        self.assertEqual(len(trace["mean_objective"]), 10)
        self.assertEqual(len(trace["evasion_rate"]), 10)
        torch.testing.assert_close(x_adv[:, :2], x[:, :2])
        self.assertTrue(torch.all(x_adv[:, 2:] >= x[:, 2:]))
        self.assertTrue(torch.all(s_after < s_before))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))


class _BoundedDummyRepair(_DummyRepairOperator):
    """Dummy repair op exposing feasible_delta_bounds (required by hd_cat_step)."""

    def feasible_delta_bounds(self, x_orig: torch.Tensor, budget_cfg: dict | None = None):
        mut = torch.ones_like(x_orig)
        for col in self.imm_cols:
            mut[:, col] = 0.0
        lo = torch.zeros_like(x_orig)
        hi = 5.0 * mut
        min_step = torch.zeros_like(x_orig)
        return lo, hi, min_step


class TestHDCAT(unittest.TestCase):
    """v0.7 HD-CAT: decoupled binary margin / malicious-subspace loss, floor weights, EMA, inner step."""

    def test_chain_decomposition_identity_equals_cross_entropy(self) -> None:
        # -log p(y|x) = softplus(u) + CE restricted to M  (benign: softplus(-u)).
        # With eta=0, tau_la=0, lambda_fine=1 and clean == adv logits the HD-CAT loss must equal CE exactly.
        set_global_seed(11)
        logits = torch.randn(32, 4, dtype=torch.float32) * 3.0
        y = torch.randint(0, 4, (32,), dtype=torch.long)
        counts = torch.tensor([100, 50, 20, 5], dtype=torch.long)
        loss_fn = HDCATLoss(benign_idx=0, mal_class_counts=counts, tau_la=0.0, eta=0.0, lambda_fine=1.0)
        got = loss_fn(logits, logits, y)
        want = torch.nn.functional.cross_entropy(logits, y)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    def test_omega_floor_and_cap(self) -> None:
        counts = torch.tensor([1000, 5000, 500, 10, 100], dtype=torch.long)
        loss_fn = HDCATLoss(benign_idx=0, mal_class_counts=counts, tau_la=0.7, eta=0.3, lambda_fine=0.5)
        omega = loss_fn.omega
        self.assertEqual(float(omega[0].item()), 1.0)  # benign branch weight fixed at 1.0
        self.assertTrue(bool(torch.all(omega >= 1.0)))
        self.assertTrue(bool(torch.all(omega <= 2.0)))
        self.assertEqual(float(omega[1].item()), 1.0)  # dominant class: floor, never down-weighted
        self.assertEqual(float(omega[3].item()), 2.0)  # rarest class: capped at 2.0

    def test_margin_matches_score_threshold_equivalence(self) -> None:
        logits = torch.tensor([[2.0, -1.0, 0.5], [-3.0, 1.0, 2.0]], dtype=torch.float32)
        loss_fn = HDCATLoss(benign_idx=0, mal_class_counts=torch.tensor([10, 5, 5]), tau_la=0.5, eta=0.2)
        u = loss_fn.compute_evasion_margin(logits)
        s_mal = compute_malicious_score_from_logits(logits, benign_idx=0)
        torch.testing.assert_close(s_mal, torch.sigmoid(-u), rtol=1e-6, atol=1e-6)

    def test_ema_warmup_and_apply(self) -> None:
        lin = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            lin.weight.zero_()
        ema = HDCATEMA(lin, decay=0.995)
        with torch.no_grad():
            lin.weight.fill_(1.0)
        ema.update(lin)
        d_eff = min(0.995, 2.0 / 11.0)  # step=1 warmup: (1+step)/(10+step)
        expected = 1.0 - d_eff
        torch.testing.assert_close(ema.shadow["weight"], torch.full((2, 2), expected), rtol=1e-6, atol=1e-6)
        ema.apply_to(lin)
        torch.testing.assert_close(lin.weight.detach(), torch.full((2, 2), expected), rtol=1e-6, atol=1e-6)

    def test_hd_cat_step_finite_backward_and_state_restored(self) -> None:
        set_global_seed(5)
        x = torch.rand(24, 5, dtype=torch.float32) * 10.0
        y = torch.tensor([0, 1, 2, 3] * 6, dtype=torch.long)
        norm = FixedAffineNorm.from_data(x, mode="standard")
        model = ResNet1D(norm=norm, in_dim=5, num_classes=4, hidden_dim=32, num_blocks=2)
        loss_fn = HDCATLoss(benign_idx=0, mal_class_counts=torch.tensor([6, 6, 6, 6]), tau_la=0.7, eta=0.2, lambda_fine=0.5)
        model.train()
        loss, metrics = hd_cat_step(
            model=model, x_phys=x, y=y, loss_fn=loss_fn, repair_op=_BoundedDummyRepair(), step_size=0.5, steps=3,
        )
        self.assertTrue(model.training)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("loss_total", metrics)
        loss.backward()
        total_grad = 0.0
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            total_grad += float(p.grad.abs().sum().item())
        self.assertGreater(total_grad, 0.0)

        # Benign-only batch: no adversarial branch, still finite
        model.zero_grad()
        y_b = torch.zeros(8, dtype=torch.long)
        loss_b, _ = hd_cat_step(
            model=model, x_phys=x[:8], y=y_b, loss_fn=loss_fn, repair_op=_BoundedDummyRepair(), step_size=0.5, steps=3,
        )
        self.assertTrue(torch.isfinite(loss_b))

        # float64 input must be rejected
        with self.assertRaises(TypeError):
            hd_cat_step(model=model, x_phys=x.double(), y=y, loss_fn=loss_fn, repair_op=_BoundedDummyRepair(), step_size=0.5)

    def test_global_la_differs_from_subspace_la_on_benign_boundary(self) -> None:
        set_global_seed(19)
        logits = torch.randn(32, 4, dtype=torch.float32) * 2.0
        y = torch.tensor([0] * 16 + [1] * 8 + [2] * 4 + [3] * 4, dtype=torch.long)
        counts = torch.tensor([1000, 500, 50, 10], dtype=torch.long)
        sub_loss = HDCATLoss(benign_idx=0, mal_class_counts=counts, tau_la=0.72, eta=0.20, lambda_fine=0.5, global_la=False)
        glb_loss = HDCATLoss(benign_idx=0, mal_class_counts=counts, tau_la=0.72, eta=0.20, lambda_fine=0.5, global_la=True)
        # Global LA shifts benign-vs-malicious logit prior while subspace LA leaves benign boundary invariant
        l_sub = sub_loss(logits, logits, y)
        l_glb = glb_loss(logits, logits, y)
        self.assertTrue(torch.isfinite(l_sub) and torch.isfinite(l_glb))
        self.assertGreater(abs(float(l_sub.item() - l_glb.item())), 1e-3)


if __name__ == "__main__":
    unittest.main()
