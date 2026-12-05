"""Phase 3A tests: CICFlowMeter extraction, Tier-1 Scapy rewrite, latency utils, and logs."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scapy.all import Ether, IP, Padding, TCP, Raw, rdpcap, wrpcap

from src.constraints.fd_dag import load_fd_dag
from src.eval.latency import (
    benchmark_cpu_single_flow,
    benchmark_gpu_batch_throughput,
    count_model_size,
)
from src.models.backbones import ResNet1D
from src.models.norm import FixedAffineNorm
from src.problem_space.cfm_wrapper import extract_pcap_to_df
from src.problem_space.tier1_scapy import canon_pair_from_5tuple, rewrite_pcap_fwd_only

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _assert_all_finite(obj: object, path: str = "") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _make_sample_tcp_pcap(path: Path) -> None:
    pkts = [
        Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
        / IP(src="10.10.0.1", dst="10.10.0.2")
        / TCP(sport=51000, dport=8080, flags="S", seq=1000),
        Ether(src="66:77:88:99:aa:bb", dst="00:11:22:33:44:55")
        / IP(src="10.10.0.2", dst="10.10.0.1")
        / TCP(sport=8080, dport=51000, flags="SA", seq=2000, ack=1001),
        Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
        / IP(src="10.10.0.1", dst="10.10.0.2")
        / TCP(sport=51000, dport=8080, flags="PA", seq=1001, ack=2001)
        / Raw(b"GET / HTTP/1.1\r\n\r\n"),
        Ether(src="66:77:88:99:aa:bb", dst="00:11:22:33:44:55")
        / IP(src="10.10.0.2", dst="10.10.0.1")
        / TCP(sport=8080, dport=51000, flags="PA", seq=2001, ack=1019)
        / Raw(b"HTTP/1.1 200 OK\r\n\r\n"),
        Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
        / IP(src="10.10.0.1", dst="10.10.0.2")
        / TCP(sport=51000, dport=8080, flags="FA", seq=1019, ack=2020),
        Ether(src="66:77:88:99:aa:bb", dst="00:11:22:33:44:55")
        / IP(src="10.10.0.2", dst="10.10.0.1")
        / TCP(sport=8080, dport=51000, flags="FA", seq=2020, ack=1020),
    ]
    for i, pkt in enumerate(pkts):
        pkt.time = 1700000000.0 + 0.01 * i
    wrpcap(str(path), pkts)


class TestPhase3Modules(unittest.TestCase):
    def test_cfm_wrapper_and_tier1_scapy_rewrite(self) -> None:
        spec = load_fd_dag(PROJECT_ROOT / "configs" / "fd_dag_cic.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            orig_pcap = tdir / "orig.pcap"
            adv_pcap = tdir / "adv.pcap"
            _make_sample_tcp_pcap(orig_pcap)

            rw = rewrite_pcap_fwd_only(
                orig_pcap,
                adv_pcap,
                delay_s_per_pkt=0.05,
                pad_bytes_per_pkt=64,
                extra_fwd_pkts=1,
                mtu=1500,
            )
            self.assertGreater(rw["added_pad_bytes"], 0)
            self.assertLess(rw["rate_retention_r1_over_r0"], 1.0)
            out_pkts = rdpcap(str(adv_pcap))
            self.assertEqual(len(out_pkts), 7)
            times = [float(p.time) for p in out_pkts]
            self.assertTrue(all(times[i] <= times[i + 1] for i in range(len(times) - 1)))
            self.assertTrue(all(len(p[IP]) <= 1500 for p in out_pkts if IP in p))

            df_adv = extract_pcap_to_df(adv_pcap, spec, tdir / "cfm_work")
            self.assertGreaterEqual(len(df_adv), 1)
            for col in spec.feature_names:
                self.assertIn(col, df_adv.columns)
            vals = df_adv[list(spec.feature_names)].to_numpy(dtype=np.float32)
            self.assertTrue(np.isfinite(vals).all())

    def test_latency_utilities(self) -> None:
        x_dummy = torch.randn(32, 83, dtype=torch.float32)
        norm = FixedAffineNorm.from_data(x_dummy, mode="standard")
        model = ResNet1D(norm, in_dim=83, num_classes=16, hidden_dim=64, num_blocks=2, dropout=0.1)
        sz = count_model_size(model)
        self.assertGreater(sz["total_params"], 0)
        cpu_m = benchmark_cpu_single_flow(model, x_dummy[0].numpy(), n_warmup=5, n_iters=20)
        self.assertGreater(cpu_m["median_ms"], 0.0)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_m = benchmark_gpu_batch_throughput(model, x_dummy[:16], device=dev, n_warmup=3, n_iters=10)
        if dev.type == "cuda":
            self.assertGreater(gpu_m["flows_per_sec"], 0.0)

    def test_slice3a_outputs_exist_and_finite(self) -> None:
        expected = [
            "results/logs/extractor_lock_meta.json",
            "results/logs/latency_overhead_cic2017.json",
            "results/logs/shap_attribution_cic2017.json",
            "results/logs/lpcv_benign_rejection.json",
            "results/logs/evasion_cost_curves_cic2017.json",
            "results/logs/tier2_testbed_results.json",
            "results/logs/tier1_pcap_closure.json",
            "results/logs/extreme_low_fpr_ablations_cic2017.json",
            "results/logs/unsw_val_tuning.json",
            "results/logs/ablations_unsw_nb15.json",
        ]
        for rel in expected:
            p = PROJECT_ROOT / rel
            self.assertTrue(p.exists(), f"Missing Slice 3A/P1 log: {p}")
            data = json.loads(p.read_text(encoding="utf-8"))
            _assert_all_finite(data, rel)

        t2 = json.loads((PROJECT_ROOT / "results" / "logs" / "tier2_testbed_results.json").read_text(encoding="utf-8"))
        for atk in ("http_dos_hulk", "tcp_portscan", "ftp_bruteforce"):
            self.assertIn(atk, t2["attacks"])
            base_lv = t2["attacks"][atk]["budget_levels"][0]
            self.assertEqual(base_lv["delay_ms"], 0.0)
            self.assertGreaterEqual(base_lv["live_model_eval"]["ProtoGuard"]["detection_rate"], 0.70)

    def test_tier1_padding_per_flow_cap_and_raw_closure_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            orig_pcap = tdir / "orig_pad.pcap"
            adv_pcap = tdir / "adv_pad.pcap"
            p1 = (
                Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
                / IP(src="10.10.0.1", dst="10.10.0.2")
                / TCP(sport=51000, dport=80, flags="S", seq=100)
                / Padding(b"\x00" * 16)
            )
            p2 = (
                Ether(src="00:11:22:33:44:55", dst="66:77:88:99:aa:bb")
                / IP(src="10.10.0.1", dst="10.10.0.2")
                / TCP(sport=51000, dport=80, flags="PA", seq=101)
                / Raw(b"GET / HTTP/1.1\r\n\r\n")
            )
            p1.time = 1700000000.0
            p2.time = 1700000000.1
            wrpcap(str(orig_pcap), [p1, p2])

            canon = canon_pair_from_5tuple("10.10.0.1", 51000, "10.10.0.2", 80, 6)
            rewrite_pcap_fwd_only(
                orig_pcap,
                adv_pcap,
                per_flow_params={canon: (2.0, 32)},
                max_flow_dur_s=0.5,
                mtu=1500,
            )
            out_pkts = rdpcap(str(adv_pcap))
            self.assertEqual(len(out_pkts), 2)
            self.assertNotIn(Padding, out_pkts[0])
            self.assertEqual(int(out_pkts[0][IP].len), 40)
            self.assertGreaterEqual(float(out_pkts[1].time), float(out_pkts[0].time))
            self.assertLessEqual(float(out_pkts[1].time) - float(out_pkts[0].time), 0.5001)

        t1_log = json.loads((PROJECT_ROOT / "results" / "logs" / "tier1_pcap_closure.json").read_text(encoding="utf-8"))
        _assert_all_finite(t1_log, "tier1_pcap_closure.json")
        self.assertTrue(str(t1_log["pcap_source"]).startswith("cic2017_raw_pcaps_test_split"))
        low_m = t1_log["regimes"]["low_budget"]["closure_metrics"]
        self.assertGreaterEqual(low_m["T_orig_flows"], 200)
        self.assertGreaterEqual(low_m["models"]["ProtoGuard"]["DR_clean"], 0.80)
        self.assertTrue(t1_log.get("adaptive_cpgd_closure"))
        self.assertIn("mcnemar_381_flows", t1_log)
        self.assertIn("direct_packet_space_bb_100_flows", t1_log)

    def test_v06_consistency_and_assets(self) -> None:
        """Verify v0.6 Union>=max, stats CI, Tier-2 n>=100 Wilson CIs, and LaTeX underscore safety."""
        import re
        from src.eval.stats import paired_wilcoxon_report

        rep = paired_wilcoxon_report([0.90, 0.91, 0.92, 0.90, 0.91, 0.92, 0.90, 0.91], [0.10, 0.11, 0.12, 0.10, 0.11, 0.12, 0.10, 0.11], min_n_for_test=8)
        self.assertIn("diff_ci95_low", rep)
        self.assertIn("diff_ci95_high", rep)
        self.assertIn("paired_diffs", rep)

        for ds in ("cic2017", "unsw_nb15"):
            s = json.loads((PROJECT_ROOT / "results" / "logs" / f"main_{ds}_summary.json").read_text(encoding="utf-8"))
            for m, md in s["methods"].items():
                f0 = md["fpr_0.1pct"]
                if m == "LightGBM-Adv":
                    self.assertGreaterEqual(f0["union_er_all"]["mean"] + 1e-9, max(f0["tree_wb_er_all"]["mean"], f0["moeva2_er_all"]["mean"]))
                else:
                    self.assertGreaterEqual(f0["union_er_all"]["mean"] + 1e-9, max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]))
                    self.assertGreaterEqual(f0["union_er_cond"]["mean"] + 1e-9, max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]))

        sig = json.loads((PROJECT_ROOT / "results" / "logs" / "significance_n8_cic2017.json").read_text(encoding="utf-8"))
        self.assertIn("joint_primary_family_holm_m6", sig)
        self.assertIn("secondary_exploratory_family_holm_m3", sig)

        t2 = json.loads((PROJECT_ROOT / "results" / "logs" / "tier2_testbed_results.json").read_text(encoding="utf-8"))
        for atk, ad in t2["attacks"].items():
            for lv in ad["budget_levels"]:
                self.assertGreaterEqual(lv["n_extracted_flows"], 100, f"Tier-2 {atk} < 100 flows")
                self.assertIn("wilson_ci95_dr", lv["live_model_eval"]["ProtoGuard"])

        macros_p = PROJECT_ROOT / "results" / "tables" / "protoguard_macros.tex"
        self.assertTrue(macros_p.exists())
        for tex_p in (PROJECT_ROOT / "results" / "tables").glob("*.tex"):
            for raw_ln in tex_p.read_text(encoding="utf-8").splitlines():
                ln = raw_ln.strip()
                if not ln or ln.startswith("%") or ln.startswith("\\newcommand"):
                    continue
                stripped = re.sub(r"\$[^$]*\$", "", ln)
                stripped = re.sub(r"\\label\{[^}]*\}", "", stripped).replace("\\_", "")
                self.assertNotIn("_", stripped, f"Unescaped underscore in {tex_p.name}: {raw_ln}")

    def test_ciciot2023_repair_and_summary(self) -> None:
        """Verify CIC-IoT-2023 32-feature repair operator, Union>=max, and Table 4d asset."""
        import pandas as pd
        import yaml
        from src.constraints.fd_dag import load_fd_dag
        from src.constraints.repair import build_repair_operator

        cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "ciciot2023.yaml").read_text(encoding="utf-8"))
        spec = load_fd_dag(PROJECT_ROOT / cfg["dataset"]["fd_dag_config"])
        rep = build_repair_operator(spec, compile_cuda=False)
        x = torch.zeros((4, len(spec.feature_names)), dtype=torch.float32)
        x[:, spec.index("tcp")] = 1.0
        x[:, spec.index("header_length")] = 20.0
        x[:, spec.index("min_packet_size")] = 60.0
        x[:, spec.index("max_packet_size")] = 1500.0
        x[:, spec.index("mean_packet_size")] = 500.0
        x[:, spec.index("std_packet_size")] = 200.0
        x[:, spec.index("packet_size_variance")] = 40000.0
        x[:, spec.index("inter_arrival_time")] = 0.01
        x[:, spec.index("rate")] = 100.0
        delta = torch.randn_like(x) * 50.0
        x_rep = rep.repair(x, delta)
        sat = rep.check_satisfaction(pd.DataFrame(x_rep.numpy(), columns=list(spec.feature_names)))
        self.assertGreaterEqual(sat["overall_all_rules_pass_rate"], 1.0 - 1e-6)

        ciot_sum = json.loads((PROJECT_ROOT / "results" / "logs" / "main_ciciot2023_summary.json").read_text(encoding="utf-8"))
        for m, md in ciot_sum["methods"].items():
            f0 = md["fpr_0.1pct"]
            if m == "LightGBM-Adv":
                self.assertGreaterEqual(f0["union_er_cond"]["mean"] + 1e-9, max(f0["tree_wb_er_cond"]["mean"], f0["moeva2_er_cond"]["mean"]))
            else:
                self.assertGreaterEqual(f0["union_er_cond"]["mean"] + 1e-9, max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]))
        self.assertTrue((PROJECT_ROOT / "results" / "tables" / "table4d_main_ciciot2023.tex").exists())

    def test_v07_hdcat_artifacts_and_holdout_support(self) -> None:
        """Verify v0.7 Stage 1 gate lock, HD-CAT ablations Union>=max, and 16-class holdout support."""
        gate = json.loads((PROJECT_ROOT / "results" / "logs" / "v07_stage1_val_gate.json").read_text(encoding="utf-8"))
        _assert_all_finite(gate, "v07_stage1_val_gate.json")
        self.assertTrue(gate["selected_config"]["gate_passed"])
        self.assertEqual(gate["selected_config"]["name"], "cfg7_la072_eta020_ema995")

        abl = json.loads((PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json").read_text(encoding="utf-8"))
        _assert_all_finite(abl, "v07_hdcat_ablations.json")
        for ds in ("cic2017", "unsw_nb15"):
            for vname in ("HD_Full", "HD_No_LA", "HD_Uniform_Omega", "HD_No_EMA"):
                f0 = abl["datasets"][ds][vname]["fpr_0.1pct"]
                self.assertGreaterEqual(f0["union_er_all"]["mean"] + 1e-9, max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]))
                self.assertGreaterEqual(f0["union_er_cond"]["mean"] + 1e-9, max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]))

        hold = json.loads((PROJECT_ROOT / "results" / "logs" / "independent_holdout_verification.json").read_text(encoding="utf-8"))
        _assert_all_finite(hold, "independent_holdout_verification.json")
        self.assertIn("per_class_support", hold)
        self.assertEqual(len(hold["per_class_support"]), 16)
        na_classes = [k for k, v in hold["per_class_support"].items() if str(v["status"]).startswith("N/A")]
        self.assertEqual(len(na_classes), 13)

    def test_v08_closure_fairness_and_clean_table6(self) -> None:
        """Verify v0.8 CPGD-AT+EMA fairness, pure HD-CAT Table 6, UNSW matched curves, aligned Tier-1, and SHA-256 manifest."""
        for ds in ("cic2017", "unsw_nb15", "ciciot2023"):
            s = json.loads((PROJECT_ROOT / "results" / "logs" / f"main_{ds}_summary.json").read_text(encoding="utf-8"))
            self.assertIn("CPGD-AT+EMA", s["methods"], f"Missing CPGD-AT+EMA in {ds}")
            f0 = s["methods"]["CPGD-AT+EMA"]["fpr_0.1pct"]
            self.assertGreaterEqual(f0["union_er_all"]["mean"] + 1e-9, max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]))
            self.assertGreaterEqual(f0["union_er_cond"]["mean"] + 1e-9, max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]))

        sig = json.loads((PROJECT_ROOT / "results" / "logs" / "significance_n8_cic2017.json").read_text(encoding="utf-8"))
        _assert_all_finite(sig, "significance_n8_cic2017.json")
        self.assertIn("CPGD-AT+EMA", sig["methods_summary"])
        comps = {r["comparator"] for r in sig["joint_primary_family_holm_m6"]}
        self.assertIn("CPGD-AT+EMA", comps)

        abl = json.loads((PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json").read_text(encoding="utf-8"))
        self.assertIn("HD_Global_LA", abl["datasets"]["cic2017"])
        self.assertIn("HD_No_DstPort", abl["datasets"]["cic2017"])
        self.assertIn("HD_Global_LA", abl["datasets"]["unsw_nb15"])

        t6_txt = (PROJECT_ROOT / "results" / "tables" / "table6_rq5_ablations.tex").read_text(encoding="utf-8")
        for legacy in ("A1\\_Bidirectional", "A3\\_No\\_Suppress", "PI-FDN", "AC-TRADES", "A6\\_No\\_DstPort"):
            self.assertNotIn(legacy, t6_txt, f"Legacy string {legacy} leaked into Table 6")

        for fname in ("v08_audit_closure.json", "v08_unsw_matched_fpr_curves.json", "v08_hdcat_extreme_low_fpr.json"):
            data = json.loads((PROJECT_ROOT / "results" / "logs" / fname).read_text(encoding="utf-8"))
            _assert_all_finite(data, fname)

        t1 = json.loads((PROJECT_ROOT / "results" / "logs" / "tier1_pcap_closure.json").read_text(encoding="utf-8"))
        self.assertIn("mcnemar_381_flows_aligned", t1)
        self.assertIn("detection_state", t1["mcnemar_381_flows_aligned"])
        self.assertIn("joint_realizable_evasion_J_over_T", t1["mcnemar_381_flows_aligned"])
        self.assertTrue(len(t1.get("mcnemar_381_flows", {})) >= 3)
        self.assertIn("CPGD-AT+EMA", t1["adaptive_cpgd_closure"])

        t2 = json.loads((PROJECT_ROOT / "results" / "logs" / "tier2_testbed_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(t2.get("pcap_batch_manifest_sha256", [])), 75)
        for ad in t2["attacks"].values():
            for lv in ad["budget_levels"]:
                self.assertIn("CPGD-AT+EMA", lv["live_model_eval"])

        lat = json.loads((PROJECT_ROOT / "results" / "logs" / "latency_overhead_cic2017.json").read_text(encoding="utf-8"))
        self.assertIn("CPGD-AT+EMA", lat["models"])
        self.assertTrue((PROJECT_ROOT / "results" / "figures" / "fig7_unsw_matched_fpr_curves.pdf").exists())
        self.assertTrue((PROJECT_ROOT / "results" / "figures" / "fig7_unsw_matched_fpr_curves.png").exists())

    def test_v09_final_closure_and_supplementary_artifact(self) -> None:
        """Verify v0.9 DstPort baseline controls, hard-accounting reconciliation, 2018 cleanup, and supplementary bundle."""
        import csv

        abl = json.loads((PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json").read_text(encoding="utf-8"))
        for vname in ("CPGD-AT_No_DstPort", "CPGD-AT+EMA_No_DstPort"):
            self.assertIn(vname, abl["datasets"]["cic2017"])
            f0 = abl["datasets"]["cic2017"][vname]["fpr_0.1pct"]
            self.assertGreaterEqual(f0["union_er_all"]["mean"] + 1e-9, max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]))
            self.assertGreaterEqual(f0["union_er_cond"]["mean"] + 1e-9, max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]))

        macros_txt = (PROJECT_ROOT / "results" / "tables" / "protoguard_macros.tex").read_text(encoding="utf-8")
        t5_txt = (PROJECT_ROOT / "results" / "tables" / "table5_problem_space_tier1_tier2.tex").read_text(encoding="utf-8")
        t4c_txt = (PROJECT_ROOT / "results" / "tables" / "table4c_significance_n8.tex").read_text(encoding="utf-8")
        t7_txt = (PROJECT_ROOT / "results" / "tables" / "table7_rq6_cross_year_and_overhead.tex").read_text(encoding="utf-8")

        self.assertIn("\\TierOneAdaptiveRateRet}{0.7629}", macros_txt)
        self.assertIn("Adaptive C-PGD & 381 & 100.0 / 100.0 & 0.7629", t5_txt)
        self.assertIn("CPGD-AT seed 43", t4c_txt)
        self.assertNotIn("CPGD-AT seed 47", t4c_txt)
        self.assertNotIn("Disjoint 2018 ProtoGuard Recovery", t7_txt)
        self.assertNotIn("RecoveryFivePctDR", macros_txt)

        art_dir = PROJECT_ROOT / "results" / "supplementary_artifact"
        self.assertTrue((art_dir / "README.md").exists())
        with (art_dir / "table4c_per_seed_diffs.csv").open("r", encoding="utf-8") as h:
            self.assertGreaterEqual(len(list(csv.reader(h))) - 1, 200)
        with (art_dir / "fig7_unsw_matched_fpr_data.csv").open("r", encoding="utf-8") as h:
            self.assertEqual(len(list(csv.reader(h))) - 1, 24)
        with (art_dir / "tier1_381_paired_events.csv").open("r", encoding="utf-8") as h:
            self.assertEqual(len(list(csv.reader(h))) - 1, 381)
        t2_man = json.loads((art_dir / "tier2_75pcap_sha256_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(t2_man["n_pcaps"], 75)
        fd_dir = art_dir / "fddag_v4_constraints_55f60ad"
        self.assertTrue((fd_dir / "extractor_lock_meta.json").exists())
        with (fd_dir / "extractor_denominator_table.csv").open("r", encoding="utf-8") as h:
            self.assertEqual(len(list(csv.reader(h))) - 1, 83)

        # Invariant 1: Exact column count across every LaTeX tabular file
        import re
        for tex_p in sorted((PROJECT_ROOT / "results" / "tables").glob("*.tex")):
            txt = tex_p.read_text(encoding="utf-8")
            m_col = re.search(r"\\begin\{tabular\}\{([^}]+)\}", txt)
            if not m_col:
                continue
            n_cols = len(re.sub(r"[^lcrp]", "", m_col.group(1)))
            for ln in txt.splitlines():
                if "\\\\" in ln and not ln.strip().startswith("%"):
                    n_amp = len(re.findall(r"(?<!\\)&", ln))
                    self.assertEqual(n_amp + 1, n_cols, f"Column mismatch in {tex_p.name}: {ln}")

        # Invariant 2: 5-seed mean train_seconds in latency_overhead_cic2017.json matches main_cic2017 logs
        lat = json.loads((PROJECT_ROOT / "results" / "logs" / "latency_overhead_cic2017.json").read_text(encoding="utf-8"))
        slugs = {
            "Undefended": "undefended", "DAE": "dae", "TRADES": "trades",
            "CPGD-AT": "cpgd_at", "CPGD-AT+EMA": "cpgd_at_ema", "CFA": "cfa",
            "Feature-Masking": "feature_masking", "LightGBM-Adv": "lightgbm_adv",
            "ProtoGuard": "protoguard",
        }
        for m, slug in slugs.items():
            trs = [
                float(json.loads((PROJECT_ROOT / f"results/logs/main_cic2017/{slug}_seed{s}.json").read_text())["train_seconds"])
                for s in range(42, 47)
            ]
            self.assertAlmostEqual(float(lat["models"][m]["train_seconds"]), float(np.mean(trs)), places=5)

        # Invariant 3: RQ3 white-box union >= max(individual white-box evaluators)
        rq3 = json.loads((PROJECT_ROOT / "results" / "logs" / "rq3_diagnostics_cic2017.json").read_text(encoding="utf-8"))
        d3 = rq3["diag3_whitebox_vs_score_bb"]["ResNet1D_ProtoGuard_seed42"]
        self.assertGreaterEqual(
            float(d3["union_strong_wb_ER_all"]) + 1e-12,
            max(float(d3["cpgd_20x1_from_main"]), float(d3["cpgd_50x10_strong"]), float(d3["caa_ER_all"])),
        )


if __name__ == "__main__":
    unittest.main()
