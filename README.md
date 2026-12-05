# ProtoGuard

Official implementation and reproducibility artifact for:

> **Extractor-Matched Realizability Auditing and Hierarchical Decoupled Adversarial Training for Low-FPR Long-Tail IoT and Enterprise Intrusion Detection**  

---

## Overview

**ProtoGuard** addresses three tightly coupled deployment bottlenecks in flow-based Network Intrusion Detection Systems (NIDS) for IoT gateways and enterprise Security Operations Centers (SOCs):

1. **Extractor-Matched Realizability Auditing (`FD-DAG`):** Causal feature-dependency graphs locked directly to flow-extractor implementations across three schemas—**CIC-IDS2017 / CSE-CIC-IDS2018** (`GintsEngelen/CICFlowMeter`, 83 features), **UNSW-NB15** (`Argus/Bro`, 42 features), and a **32-feature window-invariant CIC-IoT-2023** schema eliminating $W=10$ vs. $W=100$ packet-window count leakage—paired with an $O(1)$-pass differentiable repair operator enforcing TCP 4-byte header alignment and exact sample-denominator Bhatia–Davis variance bounds.
2. **Hierarchical Decoupled Constrained Adversarial Training (`HD-CAT`):** Decouples the operational binary evasion margin $u_\theta(x) = z_b(x) - \log\sum_{j\in\mathcal{M}} e^{z_j(x)}$ (protected by floor-bounded weights $\Omega_y \in [1,2]$) from malicious-subspace-only Logit Adjustment ($\mathcal{L}_{\mathrm{LA}}^{\mathcal{M}}$) and FP32 EMA ($\mu=0.995$) smoothing, calibrated strictly at $\mathrm{FPR} \le 0.1\%$ (down to $0.005\%$).
3. **Two-Tier Problem-Space Verification:** Closes the feature-to-packet loop via Tier-1 Scapy offline PCAP rewriting + re-extraction and a Tier-2 live Linux dual-namespace (`veth0` $\leftrightarrow$ `veth1`) TCP/IP kernel testbed.

---

## Repository Structure

```text
protoguard/
├── configs/                         # Dataset, training, and FD-DAG YAML specifications
├── docker_testbed/                  # Tier-2 live traffic attack generators & victim servers
├── results/
│   ├── logs/                        # Frozen multi-seed evaluation summaries & per-seed JSONs
│   ├── figures/                     # Paper figures (300 DPI PDF/PNG)
│   ├── tables/                      # Auto-generated LaTeX tables & macros
│   └── supplementary_artifact/      # 5-item companion reproducibility bundle
├── scripts/                         # Data preparation, training, evaluation, and asset scripts
├── src/
│   ├── attacks/                     # Direction-aware C-PGD, CAA/MoEvA2 adapter, TreeWB
│   ├── constraints/                 # FD-DAG specs and differentiable O(1) repair operators
│   ├── data/                        # Session-grouped anti-leakage preprocessing & datasets
│   ├── eval/                        # Low-FPR calibration, metrics, Wilcoxon-Holm, latency
│   ├── losses/                      # HD-CAT, AC-TRADES, and CFA losses
│   ├── models/                      # FixedAffineNorm, ResNet-1D, MLP, FT-Transformer, DAE, LightGBM
│   └── problem_space/               # CICFlowMeter wrapper, Tier-1 Scapy, Tier-2 netns runner
├── tests/                           # 32 unit & asset consistency tests
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Environment & Third-Party Setup

### 1. Python Environment (Python 3.10)
```bash
conda create -n protoguard python=3.10 -y
conda activate protoguard

# Install PyTorch matching your CUDA toolkit (tested with CUDA 12.1)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

### 2. Locked External Repositories (Not Vendored)
Clone the two pinned upstream repositories into `third_party/`:
```bash
mkdir -p third_party

# 1) TabularBench (for CAA & MoEvA2 evaluators) — locked to commit bfb7541
git clone https://github.com/serval-uni-lu/tabularbench.git third_party/tabularbench
git -C third_party/tabularbench checkout bfb75415a6a31a41ddfeef34478eea1da227d19c

# 2) GintsEngelen/CICFlowMeter (for Tier-1/Tier-2 PCAP re-extraction) — locked to commit 55f60ad
git clone https://github.com/GintsEngelen/CICFlowMeter.git third_party/CICFlowMeter
git -C third_party/CICFlowMeter checkout 55f60addd21ada7635a79ee3c596a389756552a6
```
> **Note for Tier-1 / Tier-2 PCAP Re-extraction:** Building and running `CICFlowMeter` requires **OpenJDK 8** (`JAVA_HOME` pointing to JDK 8) and `libpcap` (`jnetpcap 1.4.r1500`). Check `src/problem_space/cfm_wrapper.py` and `src/problem_space/tier2_runner.py` to ensure `JAVA_HOME` and Python executable paths match your local environment.

---

## Datasets

Raw datasets are not distributed in this repository. Please obtain them from their official sources and place/configure paths in `configs/*.yaml`:

| Dataset | Schema | Official Source | Config |
| :--- | :--- | :--- | :--- |
| **CIC-IDS2017 (Improved)** | 83 features (`CICFlowMeter 55f60ad`) | [distrinet.cs.kuleuven.be/software/cicids2017](https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html) | `configs/cic2017.yaml` |
| **UNSW-NB15** | 42 features (`Argus/Bro`) | [research.unsw.edu.au/projects/unsw-nb15-dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | `configs/unsw_nb15.yaml` |
| **CIC-IoT-2023** | 32 window-invariant features (`DPKT`) | [unb.ca/cic/datasets/iotdataset-2023.html](https://www.unb.ca/cic/datasets/iotdataset-2023.html) | `configs/ciciot2023.yaml` |
| **CSE-CIC-IDS2018** | 83 features (cross-year drift eval) | [unb.ca/cic/datasets/ids-2018.html](https://www.unb.ca/cic/datasets/ids-2018.html) | `scripts/prepare_cic2018_eval.py` |

Before running `scripts/prepare_ciciot2023_data.py`, update `dataset.raw_source_parquet` in `configs/ciciot2023.yaml` to point to your local CIC-IoT-2023 parquet file.

---

## Quick Verification & Reproduction

### 1. Run Unit & Asset Consistency Tests (32 tests)
```bash
python -m unittest discover -s tests -v
```

### 2. Data Preparation & FD-DAG Verification
```bash
python scripts/prepare_data.py --config configs/cic2017.yaml
python scripts/prepare_unsw_data.py --config configs/unsw_nb15.yaml
python scripts/prepare_ciciot2023_data.py --config configs/ciciot2023.yaml
python scripts/prepare_cic2018_eval.py
python scripts/verify_fd_dag.py
```

### 3. Main Benchmarks, Audits & Problem-Space Experiments
```bash
# RQ1: Threat realism audit
python scripts/run_rq1_threat_realism.py

# RQ2: Main baselines & ProtoGuard (HD-CAT) multi-seed benchmarks
python scripts/run_main_benchmark.py --dataset cic2017
python scripts/run_main_benchmark.py --dataset unsw_nb15
python scripts/run_ciciot2023_benchmark.py
python scripts/run_v07_stage1_val_gate.py
python scripts/run_v07_stage2_multiseed.py
python scripts/run_v07_stage3_closure.py

# Fair EMA(0.995) controls, n=8 Wilcoxon-Holm significance, and adaptive/cost audits
python scripts/run_v08_day1_audits.py
python scripts/run_v08_day2_trainings.py
python scripts/run_v08_day35_inference.py
python scripts/run_v09_nodstport_baselines.py
python scripts/compute_significance_n8.py

# RQ4, RQ6 & RQ7: Problem-space closure, cross-year drift, latency, SHAP & LPCV
python scripts/run_problem_space_and_cost.py
python scripts/run_cross_year_2017_to_2018.py --resume --methods Undefended DAE TRADES CPGD-AT CPGD-AT+EMA CFA Feature-Masking LightGBM-Adv ProtoGuard
python scripts/run_latency_shap_lpcv.py
```

### 4. Regenerate Paper Tables, Figures & Supplementary Bundle
```bash
python scripts/build_v09_supplementary_artifact.py
python scripts/generate_paper_assets.py
```

---

## Companion Reproducibility Artifact

The 5-item supplementary bundle under `results/supplementary_artifact/` provides direct auditability without re-running GPU training:
1. `table4c_per_seed_diffs.csv` — 224 rows of $n=8$ paired per-seed differences (seeds 42–49).
2. `fig7_unsw_matched_fpr_data.csv` — 24 rows of continuous matched actual-test-FPR curves on UNSW-NB15 ($0.05\%\text{--}0.50\%$).
3. `tier1_381_paired_events.csv` — 381 anonymized paired flows for exact McNemar verification.
4. `tier2_75pcap_sha256_manifest.json` — SHA-256 manifest and Wilson 95% CIs for all 75 live netns PCAP captures.
5. `fddag_v4_constraints_55f60ad/` — 83-feature extractor denominator audit table, `55f60ad` lock metadata, FD-DAG YAML specifications, and PyTorch repair code.

---

## License

This project is released under the [MIT License](LICENSE).
