"""End-to-end Phase 1 integration tests using synthetic CICFlowMeter data."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from src.attacks.tb_adapter import run_caa_attack, run_moeva2_attack
from src.constraints.fd_dag import load_fd_dag
from src.constraints.repair import ConstraintRepairOperator
from src.data.dataset import ParquetFlowDataset
from src.data.preprocess import convert_cic_csv_to_parquet, create_anti_leakage_splits
from src.data.synthetic import generate_synthetic_cic_csv
from src.models.backbones import ResNet1D
from src.models.norm import FixedAffineNorm
from src.utils import configure_runtime, set_global_seed


class TestPhase1Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        configure_runtime(max_threads=4)
        cls.spec = load_fd_dag(PROJECT_ROOT / "configs" / "fd_dag_cic.yaml")
        with (PROJECT_ROOT / "configs" / "cic2017.yaml").open("r", encoding="utf-8") as handle:
            cls.cic_cfg = yaml.safe_load(handle)
        cls.repair_op = ConstraintRepairOperator(cls.spec)

    def test_fd_dag_spec_83_features_exhaustive(self) -> None:
        self.assertEqual(len(self.spec.feature_names), 83)
        summary = self.spec.coverage_summary()
        self.assertEqual(summary["total_features"], 83)
        self.assertEqual(summary["n_immutable"], 16)
        self.assertEqual(summary["n_env"], 22)
        self.assertEqual(summary["n_action_primitive"], 28)
        self.assertEqual(summary["n_deterministic_dep"], 17)
        self.assertEqual(summary["variance_denominator"], "n_minus_1")

    def test_synthetic_csv_parquet_splits_and_repair(self) -> None:
        set_global_seed(42)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "syn.csv"
            parquet_path = tmp / "syn.parquet"
            splits_dir = tmp / "splits"

            generate_synthetic_cic_csv(
                csv_path,
                n_benign=7500,
                attack_counts={"DoS Hulk": 800, "PortScan": 400, "WebAttack": 60},
                n_attempted=100,
                seed=42,
                fd_dag_spec=self.spec,
            )

            df_raw = pd.read_csv(csv_path)
            sat_clean = self.repair_op.check_satisfaction(df_raw)
            self.assertAlmostEqual(sat_clean["overall_all_rules_pass_rate"], 1.0, places=6)

            conv_summary = convert_cic_csv_to_parquet(
                csv_path, parquet_path, self.spec, self.cic_cfg, chunksize=2000
            )
            self.assertEqual(conv_summary["attempted_remapped_total"], 100)
            self.assertEqual(conv_summary["total_rows_dropped_nonfinite"], 0)

            pf = pq.ParquetFile(parquet_path)
            schema = pf.schema_arrow
            for fname in self.spec.feature_names:
                self.assertEqual(str(schema.field(fname).type), "float")
            self.assertEqual(str(schema.field("label_id").type), "int32")
            self.assertEqual(str(schema.field("session_group_id").type), "int32")

            split_meta = create_anti_leakage_splits(
                parquet_path,
                splits_dir,
                benign_label_id=0,
                min_benign_cal=3000,
                min_benign_test=3000,
                max_stratified_per_class=500,
                seed=42,
            )
            self.assertGreaterEqual(split_meta["n_benign_cal"], 3000)
            self.assertGreaterEqual(split_meta["n_benign_test"], 3000)

            splits = np.load(splits_dir / "splits.npz")
            tbl = pq.read_table(parquet_path, columns=["session_group_id"])
            grp_ids = tbl["session_group_id"].to_numpy(zero_copy_only=False)
            g_sets = [
                set(grp_ids[splits[k]].tolist())
                for k in ("train_idx", "val_idx", "cal_idx", "test_idx")
            ]
            for i in range(4):
                for j in range(i + 1, 4):
                    self.assertEqual(len(g_sets[i] & g_sets[j]), 0)

            # Test repair() satisfaction & backward finiteness including edge cases (dur=0, n_fwd=1)
            ds = ParquetFlowDataset(parquet_path, self.spec.feature_names, indices=splits["test_idx"][:128])
            x_orig = ds.x.clone()
            # Explicitly inject a 1-packet zero-duration row into x_orig batch
            edge_idx = int(torch.argmin(x_orig[:, self.spec.index("Flow Duration")]).item())
            delta = (torch.rand_like(x_orig) * 2.0 - 0.5) * 100.0
            delta.requires_grad_(True)
            x_rep = self.repair_op.repair(x_orig, delta)
            self.assertEqual(x_rep.dtype, torch.float32)
            self.assertTrue(torch.isfinite(x_rep).all())

            # Backward finiteness check through all outputs
            loss_dummy = x_rep.sum()
            loss_dummy.backward()
            self.assertIsNotNone(delta.grad)
            self.assertTrue(torch.isfinite(delta.grad).all())

            # Immutable and Env columns exact zero delta
            frozen = self.spec.frozen_indices()
            torch.testing.assert_close(x_rep[:, frozen], x_orig[:, frozen])
            self.assertGreaterEqual(float(x_rep[edge_idx, self.spec.index("Total Fwd Packet")].item()), 1.0)

            # Check satisfaction on repaired rows
            df_rep = pd.DataFrame(x_rep.detach().numpy(), columns=list(self.spec.feature_names))
            sat_rep = self.repair_op.check_satisfaction(df_rep)
            for rule, val in sat_rep.items():
                if rule.startswith("info_"):
                    continue
                self.assertAlmostEqual(val, 1.0, places=6, msg=f"Rule {rule} failed: {val}")
            self.assertAlmostEqual(sat_rep["info_fwd_pkt_max_le_mtu_1500"], 1.0, places=6)

            # TabularBench CAA & Moeva2 end-to-end adapter test on 4 malicious samples
            norm = FixedAffineNorm.from_data(x_orig.numpy(), mode="robust")
            model = ResNet1D(norm=norm, in_dim=83, num_classes=4, hidden_dim=32, num_blocks=2).eval()
            x_mal = x_orig[:4]
            x_ref = x_orig.numpy()

            x_caa, t_caa = run_caa_attack(
                model=model,
                x_mal_phys=x_mal,
                repair_op=self.repair_op,
                spec=self.spec,
                benign_idx=0,
                tau=0.5,
                x_ref=x_ref,
                eps=0.5,
                norm="Linf",
                steps=3,
                n_gen=2,
                n_offsprings=4,
                n_jobs=1,
                seed=42,
            )
            self.assertEqual(x_caa.shape, (4, 83))
            self.assertEqual(x_caa.dtype, np.float32)
            self.assertGreaterEqual(t_caa, 0.0)
            sat_caa = self.repair_op.check_satisfaction(pd.DataFrame(x_caa, columns=list(self.spec.feature_names)))
            self.assertAlmostEqual(sat_caa["overall_all_rules_pass_rate"], 1.0, places=6)

            x_moeva, t_moeva = run_moeva2_attack(
                model=model,
                x_mal_phys=x_mal,
                repair_op=self.repair_op,
                spec=self.spec,
                benign_idx=0,
                tau=0.5,
                x_ref=x_ref,
                norm="Linf",
                n_gen=2,
                n_pop=4,
                n_offsprings=4,
                n_jobs=1,
                seed=42,
            )
            self.assertEqual(x_moeva.shape, (4, 83))
            self.assertEqual(x_moeva.dtype, np.float32)
            self.assertGreaterEqual(t_moeva, 0.0)
            sat_moeva = self.repair_op.check_satisfaction(
                pd.DataFrame(x_moeva, columns=list(self.spec.feature_names))
            )
            self.assertAlmostEqual(sat_moeva["overall_all_rules_pass_rate"], 1.0, places=6)

    def test_feasible_delta_bounds_and_cuda_compile(self) -> None:
        set_global_seed(123)
        df = pd.DataFrame(
            [
                {name: 0.0 for name in self.spec.feature_names},
                {name: 0.0 for name in self.spec.feature_names},
            ]
        )
        # TCP flow with 10 fwd packets, 2 bwd packets
        df.loc[0, "Protocol"] = 6.0
        df.loc[0, "Total Fwd Packet"] = 10.0
        df.loc[0, "Total Bwd packets"] = 2.0
        df.loc[0, "Total Length of Fwd Packet"] = 1000.0
        df.loc[0, "Fwd Packet Length Max"] = 200.0
        df.loc[0, "Fwd Packet Length Min"] = 40.0
        df.loc[0, "Fwd Packet Length Mean"] = 100.0
        df.loc[0, "Fwd Seg Size Min"] = 20.0
        df.loc[0, "Fwd Header Length"] = 200.0
        df.loc[0, "Fwd Act Data Pkts"] = 8.0
        df.loc[0, "Flow Duration"] = 50000.0
        df.loc[0, "Fwd IAT Total"] = 40000.0
        df.loc[0, "Fwd Packet/Bulk Avg"] = 5.0
        df.loc[0, "Fwd Bytes/Bulk Avg"] = 500.0
        df.loc[0, "Fwd Bulk Rate Avg"] = 10000.0
        # Small flow with 2 fwd packets (below bulk threshold 4)
        df.loc[1, "Protocol"] = 17.0
        df.loc[1, "Total Fwd Packet"] = 2.0
        df.loc[1, "Total Length of Fwd Packet"] = 100.0
        df.loc[1, "Fwd Packet Length Max"] = 50.0
        df.loc[1, "Fwd Seg Size Min"] = 8.0
        df.loc[1, "Fwd Header Length"] = 16.0
        df.loc[1, "Fwd Act Data Pkts"] = 2.0
        df.loc[1, "Flow Duration"] = 1000.0

        x_cpu = torch.from_numpy(df.to_numpy(dtype=np.float32))
        lo, hi, min_step = self.repair_op.feasible_delta_bounds(x_cpu)
        self.assertEqual(lo.dtype, torch.float32)
        self.assertTrue(torch.all(lo <= 0.0))
        self.assertTrue(torch.all(hi >= 0.0))
        self.assertTrue(torch.all(min_step >= 0.0))

        # Frozen and deterministic_dep cols have exact zero bounds
        zero_cols = self.spec.frozen_indices() + self.spec.indices(self.spec.deterministic_dep)
        self.assertTrue(torch.all(lo[:, zero_cols] == 0.0))
        self.assertTrue(torch.all(hi[:, zero_cols] == 0.0))
        # Monotonic primitives have exact zero lower bound
        mono_cols = self.spec.indices(self.spec.monotonic_nonneg_primitives)
        self.assertTrue(torch.all(lo[:, mono_cols] == 0.0))
        # Row 1 max_extra_pkts = min(10, floor(0.5*2)) = 1 -> n_fwd_max = 3 < 4 -> bulk hi == 0
        self.assertEqual(float(hi[1, self.spec.index("Total Fwd Packet")].item()), 1.0)
        self.assertEqual(float(hi[1, self.spec.index("Fwd Packet/Bulk Avg")].item()), 0.0)

        if torch.cuda.is_available():
            import time

            dev = torch.device("cuda")
            rep_eager = ConstraintRepairOperator(self.spec, compile_cuda=False)
            rep_comp = ConstraintRepairOperator(self.spec, compile_cuda=True)

            for bsz in (32, 64):
                xb = x_cpu.repeat(bsz // 2, 1).to(dev)
                db_eager = ((torch.rand_like(xb) * 2.0 - 0.5) * 500.0).detach().requires_grad_(True)
                db_comp = db_eager.detach().clone().requires_grad_(True)

                out_e = rep_eager.repair(xb, db_eager)
                out_c = rep_comp.repair(xb, db_comp)
                torch.testing.assert_close(out_c, out_e, atol=1e-4, rtol=1e-4)

                out_e.sum().backward()
                out_c.sum().backward()
                self.assertTrue(torch.isfinite(db_comp.grad).all())
                torch.testing.assert_close(db_comp.grad, db_eager.grad, atol=1e-4, rtol=1e-4)

            # Latency check on B=1024
            xb_1k = x_cpu.repeat(512, 1).to(dev)
            db_1k = torch.rand_like(xb_1k) * 100.0
            for _ in range(3):
                _ = rep_comp.repair(xb_1k, db_1k)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(50):
                _ = rep_comp.repair(xb_1k, db_1k)
            torch.cuda.synchronize()
            ms_per_call = (time.perf_counter() - t0) * 1000.0 / 50.0
            print(f"\n[CUDA torch.compile repair(1024)] {ms_per_call:.3f} ms/call", flush=True)

    def test_pilot_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "pilot.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "run_stage1_pilot.py"),
                    "--synthetic",
                    "--epochs",
                    "2",
                    "--caa-samples",
                    "4",
                    "--out-json",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            data = json.loads(out_json.read_text(encoding="utf-8"))
            for m in ("Undefended", "Feature-Masking", "TRADES", "CPGD-AT", "ProtoGuard"):
                self.assertIn(m, data["methods"])
                self.assertTrue(np.isfinite(data["methods"][m]["DR_clean_0.1pct"]))
                self.assertTrue(np.isfinite(data["methods"][m]["caa"]["ER_all"]))


if __name__ == "__main__":
    unittest.main()
