"""Generate all publication-ready LaTeX tables and 300-DPI vector figures from verified JSON logs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

METHODS_ORDER = [
    "Undefended",
    "DAE",
    "TRADES",
    "CPGD-AT",
    "CPGD-AT+EMA",
    "CFA",
    "Feature-Masking",
    "LightGBM-Adv",
    "ProtoGuard",
]


def _tex_esc(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _fmt_ms(entry: dict[str, Any] | None, decimals: int = 4, scale: float = 1.0) -> str:
    if entry is None or entry.get("mean") is None:
        return "--"
    m = float(entry["mean"]) * scale
    sd = float(entry.get("std", 0.0) or 0.0) * scale
    return f"{m:.{decimals}f} $\\pm$ {sd:.{decimals}f}"


def _fmt_pct_ms(entry: dict[str, Any] | None, decimals: int = 2) -> str:
    return _fmt_ms(entry, decimals=decimals, scale=100.0)


def _fmt_float(val: float | None, decimals: int = 4, scale: float = 1.0) -> str:
    if val is None or not np.isfinite(val):
        return "--"
    return f"{float(val) * scale:.{decimals}f}"


def _fmt_union_micro(f0: dict[str, Any]) -> str:
    c = f0.get("union_er_cond_micro_pop")
    a = f0.get("union_er_all_micro_pop")
    if c is None or a is None or c.get("mean") is None or a.get("mean") is None:
        return "--"
    return f"{c['mean']*100:.2f} ({a['mean']*100:.2f})"


def _load_json(rel: str) -> Any:
    with (PROJECT_ROOT / rel).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _generate_tables(tables_dir: Path) -> list[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    meta17 = _load_json("data/splits/cic2017/split_metadata.json")
    meta_unsw = _load_json("data/splits/unsw_nb15/split_metadata.json")
    meta18 = _load_json("data/splits/cic2018_eval/split_metadata.json")
    ext_meta = _load_json("results/logs/extractor_lock_meta.json")
    fd17_txt = (PROJECT_ROOT / "results/logs/fd_dag_cic2017_audit.txt").read_text(encoding="utf-8")
    fd15_txt = (PROJECT_ROOT / "results/logs/fd_dag_unsw_audit.txt").read_text(encoding="utf-8")
    main17 = _load_json("results/logs/main_cic2017_summary.json")
    main15 = _load_json("results/logs/main_unsw_nb15_summary.json")
    sig_n8 = _load_json("results/logs/significance_n8_cic2017.json")
    mlp17 = _load_json("results/logs/mlp_cic2017_summary.json")
    rq1 = _load_json("results/logs/rq1_threat_realism_cic2017.json")
    t1 = _load_json("results/logs/tier1_pcap_closure.json")
    t2 = _load_json("results/logs/tier2_testbed_results.json")
    abl = _load_json("results/logs/ablations_cic2017_summary.json")
    v07_abl_p = PROJECT_ROOT / "results/logs/v07_hdcat_ablations.json"
    v07_abl = _load_json("results/logs/v07_hdcat_ablations.json") if v07_abl_p.exists() else None
    uabl_p = PROJECT_ROOT / "results/logs/ablations_unsw_nb15.json"
    uabl = _load_json("results/logs/ablations_unsw_nb15.json") if uabl_p.exists() else None
    pauc_p = PROJECT_ROOT / "results/logs/matched_fpr_pauc_audit.json"
    pauc = _load_json("results/logs/matched_fpr_pauc_audit.json") if pauc_p.exists() else None
    ciot_p = PROJECT_ROOT / "results/logs/main_ciciot2023_summary.json"
    ciot = _load_json("results/logs/main_ciciot2023_summary.json") if ciot_p.exists() else None
    meta_ciot_p = PROJECT_ROOT / "data/splits/ciciot2023/split_metadata.json"
    meta_ciot = _load_json("data/splits/ciciot2023/split_metadata.json") if meta_ciot_p.exists() else None
    fd_ciot_p = PROJECT_ROOT / "results/logs/fd_dag_ciciot2023_audit.txt"
    fd_ciot_txt = fd_ciot_p.read_text(encoding="utf-8") if fd_ciot_p.exists() else ""
    drift = _load_json("results/logs/cross_year_2017_to_2018.json")
    lat = _load_json("results/logs/latency_overhead_cic2017.json")
    lpcv = _load_json("results/logs/lpcv_benign_rejection.json")

    # Hard v0.6 Union >= max(single) assertions across all summaries
    for ds_name, sum_obj in (("CIC-IDS2017", main17), ("UNSW-NB15", main15)):
        for m, md in sum_obj["methods"].items():
            f0 = md["fpr_0.1pct"]
            if m == "LightGBM-Adv":
                assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["tree_wb_er_all"]["mean"], f0["moeva2_er_all"]["mean"]), f"{ds_name} {m} Union_all violation"
                assert f0["union_er_cond"]["mean"] + 1e-12 >= max(f0["tree_wb_er_cond"]["mean"], f0["moeva2_er_cond"]["mean"]), f"{ds_name} {m} Union_cond violation"
            else:
                assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]), f"{ds_name} {m} Union_all violation"
                assert f0["union_er_cond"]["mean"] + 1e-12 >= max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]), f"{ds_name} {m} Union_cond violation"
    for m, md in mlp17["methods"].items():
        f0 = md["fpr_0.1pct"]
        assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]), f"MLP {m} Union violation"
    for v, vd in list(abl["references"].items()) + list(abl["variants"].items()):
        f0 = vd["fpr_0.1pct"]
        assert f0["union_ER_all"]["mean"] + 1e-12 >= max(f0["caa_ER_all"]["mean"], f0["cpgd_sub_ER_all"]["mean"]), f"Abl {v} Union violation"
    if uabl is not None:
        for v, vd in uabl["variants"].items():
            f0 = vd["fpr_0.1pct"]
            assert f0["union_ER_all"]["mean"] + 1e-12 >= max(f0["caa_ER_all"]["mean"], f0["cpgd_sub_ER_all"]["mean"]), f"UNSW Abl {v} Union violation"
    if v07_abl is not None:
        for ds_k, ds_vars in v07_abl["datasets"].items():
            for v, vd in ds_vars.items():
                f0 = vd["fpr_0.1pct"]
                assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]), f"HD-CAT Abl {ds_k} {v} Union_all violation"
                assert f0["union_er_cond"]["mean"] + 1e-12 >= max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]), f"HD-CAT Abl {ds_k} {v} Union_cond violation"

    def _extract_pass_rate(txt: str) -> float:
        for line in txt.splitlines():
            if "overall_all_rules_pass_rate" in line:
                return float(line.split(":")[-1].strip())
        return float("nan")

    pr17 = _extract_pass_rate(fd17_txt)
    pr15 = _extract_pass_rate(fd15_txt)

    # 1. Table 2: Datasets, anti-leakage splits & FD-DAG coverage
    t2_lines = [
        "% Auto-generated from split_metadata.json and FD-DAG audits",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Dataset Statistics, Session-Grouped Anti-Leakage Splits, and Extractor-Matched FD-DAG Coverage.}",
        "\\label{tab:datasets_fd_dag}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        "Dataset & Extractor (Locked) & Features & Classes & Train & Val & Cal ($N_b^{\\mathrm{cal}}$) & Test ($N_b^{\\mathrm{test}}$) & FD-DAG ($|\\mathcal{F}_{\\mathrm{imm}}/\\mathcal{F}_{\\mathrm{env}}/\\mathcal{F}_{\\mathrm{act}}^+/\\mathcal{F}_{\\mathrm{dep}}^{\\mathrm{det}}|$) & Pre-Repair Pass \\\\",
        "\\midrule",
        (
            f"CIC-IDS2017 (Imp.) & CICFlowMeter ({ext_meta['git_commit'][:7]}) & 83 & {meta17['num_classes']} & "
            f"{meta17['split_sizes']['train']:,} & {meta17['split_sizes']['val']:,} & "
            f"{meta17['split_sizes']['cal']:,} ({meta17['n_benign_cal']:,}) & "
            f"{meta17['split_sizes']['test']:,} ({meta17['n_benign_test']:,}) & 16 / 22 / 28 / 17 & {pr17*100:.2f}\\% \\\\"
        ),
        (
            f"UNSW-NB15 & Argus/Bro & 42 & {meta_unsw['num_classes']} & "
            f"{meta_unsw['split_sizes']['train']:,} & {meta_unsw['split_sizes']['val']:,} & "
            f"{meta_unsw['split_sizes']['cal']:,} ({meta_unsw['n_benign_cal']:,}) & "
            f"{meta_unsw['split_sizes']['test']:,} ({meta_unsw['n_benign_test']:,}) & 14 / 18 / 6 / 4 & {pr15*100:.2f}\\% \\\\"
        ),
        (
            f"CSE-CIC-IDS2018 (Drift) & CICFlowMeter ({ext_meta['git_commit'][:7]}) & 83 & 7 coarse (15 fine) & "
            f"-- & -- & {meta18['n_benign_cal']:,} ({meta18['n_benign_cal']:,}) & "
            f"{meta18['n_test_total']:,} ({meta18['n_benign_test']:,}) & 16 / 22 / 28 / 17 & -- \\\\"
        ),
    ]
    if meta_ciot is not None and fd_ciot_txt:
        pr_ciot = _extract_pass_rate(fd_ciot_txt)
        t2_lines.append(
            f"CIC-IoT-2023 (32-inv.) & DPKT (Window-Inv.) & 32 & {meta_ciot['num_classes']} & "
            f"{meta_ciot['split_sizes']['train']:,} & {meta_ciot['split_sizes']['val']:,} & "
            f"{meta_ciot['split_sizes']['cal']:,} ({meta_ciot['n_benign_cal']:,}) & "
            f"{meta_ciot['split_sizes']['test']:,} ({meta_ciot['n_benign_test']:,}) & 16 / 1 / 13 / 2 & {pr_ciot*100:.2f}\\% \\\\"
        )
    t2_lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
    ])
    p = tables_dir / "table2_dataset_splits.tex"
    p.write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 2. Table 3: RQ1 Threat Realism
    t3_lines = [
        "% Auto-generated from results/logs/rq1_threat_realism_cic2017.json",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{RQ1: Threat Realism Audit on CIC-IDS2017 Stratified Malicious Test Flows ($N = "
        + str(rq1["n_stratified_mal_flows"])
        + "$, $0.1\\%$ Target FPR).}",
        "\\label{tab:rq1_threat_realism}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "Defense (Seed 42) & Threat Model & Feature $\\mathrm{ER}_{\\mathrm{all}}$ & $\\mathrm{ER}_{\\mathrm{micro}}$ & Imm. Viol. & Bwd Env Viol. & Prim. Viol. & Bhatia--Davis Viol. & TCP-4B Viol. & FD-DAG Pass \\\\",
        "\\midrule",
    ]
    threat_labels = [
        ("Unconstrained_PGD_Linf", "Unconstrained PGD-$L_\\infty$"),
        ("Symmetric_Constrained_NoDAG", "Symmetric Constrained (No-DAG)"),
        ("FD_DAG_v4_CPGD", "FD-DAG (Ours)"),
    ]
    for m in ("Undefended", "TRADES", "CPGD-AT", "ProtoGuard"):
        threats = rq1["methods"][m]["threats"]
        for tk, t_disp in threat_labels:
            ev = threats[tk]["feature_space_evasion"]
            pv = threats[tk]["physical_validity_audit"]
            t3_lines.append(
                f"{_tex_esc(m)} & {t_disp} & {ev['ER_all']*100:.2f}\\% & {ev['ER_all_micro_pop']*100:.2f}\\% & "
                f"{pv['immutable_violation_rate']*100:.2f}\\% & {pv['bwd_env_violation_rate']*100:.2f}\\% & "
                f"{pv['monotonic_nonneg_primitive_violation_rate']*100:.2f}\\% & "
                f"{pv['bhatia_davis_sample_violation_rate']*100:.2f}\\% & "
                f"{pv['tcp_4byte_align_violation_rate']*100:.2f}\\% & {pv['fd_dag_overall_pass_rate']*100:.2f}\\% \\\\"
            )
        if m != "ProtoGuard":
            t3_lines.append("\\midrule")
    t3_lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    p = tables_dir / "table3_rq1_threat_realism.tex"
    p.write_text("\n".join(t3_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 3. Table 4 Helper (Main CIC2017 & UNSW-NB15, reporting ER_cond alongside ER_all)
    def _build_main_table(summary: dict[str, Any], ds_label: str, caption: str, tab_label: str, include_lat: bool) -> str:
        cols = "l" + "c" * (12 if include_lat else 10)
        hdr = (
            "Defense & Clean Macro-F1 & Test FPR (\\%) & $\\mathrm{DR}_{\\mathrm{clean}}$ (\\%) & Min. Recall (Alert / Fine \\%) & "
            "CAA/TreeWB $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & CAA Micro / Macro (\\%) & C-PGD$_{\\mathrm{sub}}$ $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & "
            "Union $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & Union$_{\\mathrm{micro}}$ $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & MoEvA2 $\\mathrm{ER}_{\\mathrm{cond}}$ (\\%)"
        )
        if include_lat:
            hdr += " & CPU 1t (ms) & CPU 8t / GPU (kFPS)"
        lines = [
            f"% Auto-generated main Table 4 for {ds_label}",
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\label{{{tab_label}}}",
            "\\resizebox{\\textwidth}{!}{%",
            f"\\begin{{tabular}}{{{cols}}}",
            "\\toprule",
            hdr + " \\\\",
            "\\midrule",
        ]
        for m in METHODS_ORDER:
            md = summary["methods"][m]
            f0 = md["fpr_0.1pct"]
            min_a = _fmt_pct_ms(f0["minority_alert_recall"], 2)
            min_f = _fmt_pct_ms(f0["minority_fine_recall"], 2)
            if m == "LightGBM-Adv":
                wb_s = f"{f0['tree_wb_er_cond']['mean']*100:.2f} ({f0['tree_wb_er_all']['mean']*100:.2f})"
                cpgd_s = "--"
                caa_mm = "--"
            else:
                wb_s = f"{f0['caa_er_cond']['mean']*100:.2f} ({f0['caa_er_all']['mean']*100:.2f})"
                cpgd_s = f"{f0['cpgd_sub_er_cond']['mean']*100:.2f} ({f0['cpgd_sub_er_all']['mean']*100:.2f})"
                caa_mic = _fmt_float(f0["caa_er_all_micro_pop"]["mean"], 2, 100.0) if "caa_er_all_micro_pop" in f0 else "--"
                caa_mac = _fmt_float(f0["caa_er_all_macro_pop"]["mean"], 2, 100.0) if "caa_er_all_macro_pop" in f0 else "--"
                caa_mm = f"{caa_mic} / {caa_mac}"
            uni_s = f"{f0['union_er_cond']['mean']*100:.2f} ({f0['union_er_all']['mean']*100:.2f})"
            mov = _fmt_pct_ms(f0.get("moeva2_er_cond") or f0.get("moeva2_er_all"), 2)
            row = (
                f"{_tex_esc(m)} & {_fmt_ms(f0['clean_macro_f1'], 4)} & {_fmt_pct_ms(f0['test_fpr'], 3)} & "
                f"{_fmt_pct_ms(f0['DR_clean'], 2)} & {min_a} / {min_f} & {wb_s} & {caa_mm} & {cpgd_s} & {uni_s} & {_fmt_union_micro(f0)} & {mov}"
            )
            if include_lat and m in lat["models"]:
                lm = lat["models"][m]
                cpu_ms = f"{lm['cpu_single_flow_omp1']['median_ms']:.3f}"
                c8_k = lm["cpu_batch_256_8threads"]["flows_per_sec"] / 1000.0
                fps_k = lm["batch_256_throughput"]["flows_per_sec"] / 1000.0
                dev_tag = "CPU" if lm["batch_256_throughput"]["device"] != "cuda" else f"{fps_k:.1f}"
                row += f" & {cpu_ms} & {c8_k:.1f} / {dev_tag}"
            elif include_lat:
                row += " & -- & --"
            lines.append(row + " \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}}"])
        if ds_label == "CIC-IDS2017":
            j_info = []
            for r in sig_n8["joint_primary_family_holm_m6"]:
                if r["metric"] != "CAA_ER_all_0.1pct":
                    continue
                if r.get("posthoc_ema_m2"):
                    j_info.append(
                        f"{_tex_esc(r['comparator'])} (post-hoc $m=2$): $p_{{\\mathrm{{raw}}}}={r['p_value_raw']:.4f}$, $p_{{\\mathrm{{Holm}},m=2}}={r['p_value_holm_ema_m2']:.4f}$"
                    )
                else:
                    dir_tag = f" ({_tex_esc(r['comparator'])} better)" if r.get("direction") == "Comparator_better" else ""
                    j_info.append(
                        f"{_tex_esc(r['comparator'])}: $p_{{\\mathrm{{Holm}},m=6}}={r['p_value_holm_m6']:.4f}${dir_tag}"
                    )
            lines.append("\\vspace{2pt}")
            lines.append("\\footnotesize\\textit{Note:} $n=5$ paired seeds (42--46) mean $\\pm$ std (same-seed paired evaluation including CPGD-AT+EMA(0.995)). Conditional evasion $\\mathrm{ER}_{\\mathrm{cond}}$ is reported alongside $\\mathrm{ER}_{\\mathrm{all}}$ on the identical subset; Union is class-unweighted, whereas Union$_{\\mathrm{micro}}$ re-weights by raw test-population count. Formal $n=8$ (42--49) planned primary ($m=6$) and post-hoc EMA ($m=2$) CAA comparisons vs ProtoGuard: " + "; ".join(j_info) + ".")
        lines.append("\\end{table*}")
        return "\n".join(lines) + "\n"

    p = tables_dir / "table4_main_cic2017.tex"
    p.write_text(
        _build_main_table(
            main17,
            "CIC-IDS2017",
            "Main Defense Benchmark on CIC-IDS2017 (ResNet-1D Backbone, Target $0.1\\%$ FPR, $n=5$ Paired Seeds).",
            "tab:main_cic2017",
            include_lat=True,
        ),
        encoding="utf-8",
    )
    written.append(p)

    p = tables_dir / "table4_main_unsw_nb15.tex"
    p.write_text(
        _build_main_table(
            main15,
            "UNSW-NB15",
            "Main Defense Benchmark on UNSW-NB15 (ResNet-1D Backbone, Target $0.1\\%$ FPR, $n=5$ Paired Seeds).",
            "tab:main_unsw",
            include_lat=False,
        ),
        encoding="utf-8",
    )
    written.append(p)

    # 4. Table 4b: Secondary MLP Backbone (CIC2017, n=3)
    mlp_lines = [
        "% Auto-generated from results/logs/mlp_cic2017_summary.json",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Secondary Backbone (MLP) Generalization on CIC-IDS2017 ($0.1\\%$ Target FPR, $n=3$ Seeds 42--44).}",
        "\\label{tab:mlp_secondary}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Defense & Clean Macro-F1 & $\\mathrm{DR}_{\\mathrm{clean}}$ (\\%) & Min. Alert / Fine (\\%) & CAA $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & C-PGD$_{\\mathrm{sub}}$ $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & Union $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & MoEvA2 $\\mathrm{ER}_{\\mathrm{cond}}$ (\\%) \\\\",
        "\\midrule",
    ]
    for m in ("TRADES", "CPGD-AT", "Feature-Masking", "ProtoGuard"):
        md = mlp17["methods"][m]
        f0 = md["fpr_0.1pct"]
        mlp_lines.append(
            f"{_tex_esc(m)} & {_fmt_ms(md['clean_macro_f1'], 4)} & {_fmt_pct_ms(f0['DR_clean'], 2)} & "
            f"{_fmt_pct_ms(f0['minority_alert_recall'], 2)} / {_fmt_pct_ms(f0['minority_fine_recall'], 2)} & "
            f"{f0['caa_er_cond']['mean']*100:.2f} ({f0['caa_er_all']['mean']*100:.2f}) & "
            f"{f0['cpgd_sub_er_cond']['mean']*100:.2f} ({f0['cpgd_sub_er_all']['mean']*100:.2f}) & "
            f"{f0['union_er_cond']['mean']*100:.2f} ({f0['union_er_all']['mean']*100:.2f}) & "
            f"{_fmt_pct_ms(f0['moeva2_er_cond'], 2)} \\\\"
        )
    mlp_lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}"])
    p = tables_dir / "table4b_mlp_secondary.tex"
    p.write_text("\n".join(mlp_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 4c. Table 4c: Formal n=8 Significance (Planned Primary m=6 + Post-hoc EMA m=2 vs Secondary m=4)
    sig_lines = [
        "% Auto-generated from results/logs/significance_n8_cic2017.json",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Formal $n=8$ Paired Wilcoxon Tests (Seeds 42--49): Planned Primary Family ($m=6$ Holm), Post-hoc EMA ($m=2$ Holm), and Secondary Exploratory ($m=4$ Holm).}",
        "\\label{tab:significance_n8}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Family & Metric & Comparator vs ProtoGuard & Base Mean & ProtoGuard Mean & Paired Diff (95\\% $t$-CI) & $p_{\\mathrm{Holm}}$ ($p_{\\mathrm{all}}$) & Conclusion \\\\",
        "\\midrule",
    ]
    sig_metric_map = {
        "CAA_ER_all_0.1pct": "CAA $\\mathrm{ER}_{\\mathrm{all}}$",
        "DR_clean_0.1pct": "$\\mathrm{DR}_{\\mathrm{clean}}$",
        "clean_macro_f1": "Clean Macro-F1",
        "minority_alert_recall_0.1pct": "Min. Alert Recall",
        "minority_fine_recall_0.1pct": "Min. Fine Recall",
        "Union_ER_cond_0.1pct": "Union $\\mathrm{ER}_{\\mathrm{cond}}$",
        "Union_ER_cond_micro_pop_0.1pct": "Union$_{\\mathrm{micro}}$ $\\mathrm{ER}_{\\mathrm{cond}}$",
    }
    sig_dir_map = {
        "ProtoGuard_better": "ProtoGuard Better",
        "Comparator_better": "Comparator Better",
        "No_sig_diff": "No Sig. Diff.",
    }
    sec_keep_metrics = {
        "clean_macro_f1",
        "minority_alert_recall_0.1pct",
        "minority_fine_recall_0.1pct",
        "Union_ER_cond_0.1pct",
        "Union_ER_cond_micro_pop_0.1pct",
    }
    for r in sig_n8["joint_primary_family_holm_m6"]:
        ci = r["ci95_diff"]
        scale = 100.0
        ni_tag = " (Non-Inf. $\\Delta_{\\mathrm{NI}}=2\\%$)" if r.get("non_inferior_95ci") else ""
        if r.get("posthoc_ema_m2"):
            fam_lbl = "Post-hoc EMA ($m=2$)"
            p_main = f"{r['p_value_holm_ema_m2']:.4f}"
        else:
            fam_lbl = "Planned Primary ($m=6$)"
            p_main = f"{r['p_value_holm_m6']:.4f}"
        p_all = r.get("p_value_holm_all")
        p_str = f"{p_main} ({p_all:.4f})" if p_all is not None else p_main
        m_disp = sig_metric_map.get(r["metric"], _tex_esc(r["metric"]))
        d_disp = sig_dir_map.get(r["direction"], _tex_esc(r["direction"]))
        sig_lines.append(
            f"{fam_lbl} & {m_disp} & {_tex_esc(r['comparator'])} & "
            f"{r['base_mean']*scale:.2f}\\% & {r['prop_mean']*scale:.2f}\\% & "
            f"{r['diff_mean']*scale:+.2f}pp [{ci[0]*scale:+.2f}, {ci[1]*scale:+.2f}] & "
            f"{p_str} & {d_disp}{ni_tag} \\\\"
        )
    sig_lines.append("\\midrule")
    for mk, rows in sig_n8.get("secondary_exploratory_family_holm_m3", {}).items():
        if mk not in sec_keep_metrics:
            continue
        scale = 1.0 if "f1" in mk.lower() else 100.0
        unit = "" if scale == 1.0 else "\\%"
        mk_disp = sig_metric_map.get(mk, _tex_esc(mk))
        for r in rows:
            sig_lines.append(
                f"Secondary ($m=4$) & {mk_disp} & {_tex_esc(r['comparator'])} & "
                f"{r['base_mean']*scale:.3f}{unit} & {r['prop_mean']*scale:.3f}{unit} & "
                f"{r['diff_mean']*scale:+.3f}{unit} & {r['p_value_holm_m3']:.4f} & "
                f"{'Sig.' if r['significant_0.05_holm_m3'] else 'N.S.'} \\\\"
            )
    sig_lines.extend([
        "\\bottomrule",
        "\\end{tabular}}",
        "\\vspace{2pt}",
        "\\footnotesize\\textit{Note:} With $n=8$ paired seeds (42--49), the minimum possible exact two-sided Wilcoxon $p_{\\mathrm{raw}}$ is $2/2^8 = 0.0078125$; pooling all $m=8$ tests yields a mathematical Holm floor of $8 \\times 0.0078125 = 0.0625 > 0.05$ ($p_{\\mathrm{all}}$ shown in parentheses). Because parametric paired $t$-CIs assume normality, a single heavy-tailed seed difference (e.g., CPGD-AT seed 43 at -10.39pp inflating $s_d$; CPGD-AT+EMA seed 47 at -10.04pp) can cause the 95\\% $t$-CI to span zero even when all $8/8$ seeds favor ProtoGuard ($p_{\\mathrm{raw}}=0.0078$). Population-weighted CAA secondary tests (archived in the companion reproducibility bundle) yield consistent significance ($p_{\\mathrm{Holm}}=0.0312$ vs TRADES, CPGD-AT, and CPGD-AT+EMA).",
        "\\end{table*}",
    ])
    p = tables_dir / "table4c_significance_n8.tex"
    p.write_text("\n".join(sig_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 5. Appendix Table: 1% FPR + Fixed-DR Test FPR
    app_lines = [
        "% Auto-generated 1% FPR and fixed-DR FPR table",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Supplementary Operating Points: $1.0\\%$ Calibrated FPR and Fixed-Target DR ($95\\%$, $99\\%$) Test FPR ($n=5$).}",
        "\\label{tab:appendix_1pct_fixed_dr}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Dataset & Defense & 1\\% FPR Test FPR (\\%) & 1\\% $\\mathrm{DR}_{\\mathrm{clean}}$ (\\%) & 1\\% CAA/TreeWB $\\mathrm{ER}_{\\mathrm{all}}$ (\\%) & 1\\% Union $\\mathrm{ER}_{\\mathrm{all}}$ (\\%) & 1\\% MoEvA2 $\\mathrm{ER}_{\\mathrm{all}}$ (\\%) & Fixed DR=95\\% FPR (\\%) & Fixed DR=99\\% FPR (\\%) \\\\",
        "\\midrule",
    ]
    for ds_name, s_obj in (("CIC-IDS2017", main17), ("UNSW-NB15", main15)):
        for m in METHODS_ORDER:
            md = s_obj["methods"][m]
            f10 = md["fpr_1pct"]
            f00 = md["fpr_0.1pct"]
            app_lines.append(
                f"{ds_name} & {_tex_esc(m)} & {_fmt_pct_ms(f10['test_fpr'], 3)} & {_fmt_pct_ms(f10['DR_clean'], 2)} & "
                f"{_fmt_pct_ms(f10.get('caa_er_all'), 2)} & {_fmt_pct_ms(f10.get('union_er_all'), 2)} & {_fmt_pct_ms(f10.get('moeva2_er_all'), 2)} & "
                f"{_fmt_pct_ms(f00['fixed_dr95_test_fpr'], 3)} & {_fmt_pct_ms(f00['fixed_dr99_test_fpr'], 3)} \\\\"
            )
        if ds_name == "CIC-IDS2017":
            app_lines.append("\\midrule")
    app_lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    p = tables_dir / "table4_appendix_1pct_and_fixed_dr.tex"
    p.write_text("\n".join(app_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 6. Table 5: Problem-Space Tier-1 & Tier-2
    t5_lines = [
        "% Auto-generated from results/logs/tier1_pcap_closure.json and tier2_testbed_results.json",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Two-Tier Problem-Space Verification: Tier-1 Scapy Offline Closure and Tier-2 Live Linux Netns TCP/IP Testbed.}",
        "\\label{tab:problem_space_tier1_tier2}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccccc}",
        "\\toprule",
        "Tier / Attack & Budget Regime & Flows & $R/T$ or FD-DAG (\\%) & $r_1/r_0$ & Dur. Inf. & ProtoGuard ER & CPGD-AT ER & CPGD-AT+EMA ER & TRADES ER & Undefended ER & Live $-$ Frozen $\\mathcal{F}_{\\mathrm{env}}$ (PG) \\\\",
        "\\midrule",
    ]
    t5_regime_map = {
        "low_budget": "Low Budget",
        "moderate_budget": "Moderate Budget",
        "high_budget": "High Budget",
    }
    t5_atk_map = {
        "http_dos_hulk": "HTTP DoS Hulk",
        "tcp_portscan": "TCP PortScan",
        "ftp_bruteforce": "FTP BruteForce",
    }
    for reg_name, rd in t1["regimes"].items():
        cm = rd["closure_metrics"]
        rw = rd["rewriter_stats"]
        ms = cm["models"]
        ema_jt = f"{ms['CPGD-AT+EMA']['J_over_T']*100:.1f}\\%" if "CPGD-AT+EMA" in ms else "--"
        reg_disp = t5_regime_map.get(reg_name, _tex_esc(reg_name))
        t5_lines.append(
            f"Tier-1 Offline & {reg_disp} & {cm['T_orig_flows']} & "
            f"{cm['R_over_T']*100:.1f} / {cm['fd_dag_adv_overall_pass_rate']*100:.1f} & "
            f"{rw['rate_retention_r1_over_r0']:.4f} & +{rw['duration_inflation']*100:.1f}\\% & "
            f"{ms['ProtoGuard']['J_over_T']*100:.1f}\\% & {ms['CPGD-AT']['J_over_T']*100:.1f}\\% & "
            f"{ema_jt} & {ms['TRADES']['J_over_T']*100:.1f}\\% & {ms['Undefended']['J_over_T']*100:.1f}\\% & -- \\\\"
        )
    adap_c = t1.get("adaptive_cpgd_closure", {})
    adap_note = ""
    if adap_c:
        adap_models = [m for m in ("ProtoGuard", "CPGD-AT", "CPGD-AT+EMA", "TRADES", "Undefended") if m in adap_c]
        t_adap = adap_c["ProtoGuard"]["closure_metrics"]["T_orig_flows"]
        mean_rt = float(np.mean([adap_c[m]["closure_metrics"]["R_over_T"] for m in adap_models]))
        mean_fd = float(np.mean([adap_c[m]["closure_metrics"]["fd_dag_adv_overall_pass_rate"] for m in adap_models]))
        mean_r1r0 = float(np.mean([adap_c[m]["rewriter_stats"]["rate_retention_r1_over_r0"] for m in adap_models]))
        mean_dinf = float(np.mean([adap_c[m]["rewriter_stats"]["duration_inflation"] for m in adap_models]))
        ema_adap = (
            f"{adap_c['CPGD-AT+EMA']['closure_metrics']['models']['CPGD-AT+EMA']['J_over_T']*100:.1f}\\%"
            if "CPGD-AT+EMA" in adap_c
            else "--"
        )
        t5_lines.append(
            f"Tier-1 Offline & Adaptive C-PGD & {t_adap} & "
            f"{mean_rt*100:.1f} / {mean_fd*100:.1f} & "
            f"{mean_r1r0:.4f} & +{mean_dinf*100:.1f}\\% & "
            f"{adap_c['ProtoGuard']['closure_metrics']['models']['ProtoGuard']['J_over_T']*100:.1f}\\% & "
            f"{adap_c['CPGD-AT']['closure_metrics']['models']['CPGD-AT']['J_over_T']*100:.1f}\\% & "
            f"{ema_adap} & "
            f"{adap_c['TRADES']['closure_metrics']['models']['TRADES']['J_over_T']*100:.1f}\\% & "
            f"{adap_c['Undefended']['closure_metrics']['models']['Undefended']['J_over_T']*100:.1f}\\% & -- \\\\"
        )
        fs_cmp = ", ".join(
            f"{_tex_esc(m)} ({adap_c[m]['feature_space_ER_all']*100:.1f}\\% $\\to$ "
            f"{adap_c[m]['closure_metrics']['models'][m]['J_over_T']*100:.1f}\\%)"
            for m in adap_models
        )
        adap_note = f" Adaptive C-PGD feature-space $\\to$ problem-space $J/T$: {fs_cmp}."
    bb100 = t1.get("direct_packet_space_bb_100_flows", {})
    if bb100:
        bm = bb100["methods"]
        bb_models = [m for m in ("ProtoGuard", "CPGD-AT", "CPGD-AT+EMA", "TRADES", "Undefended") if m in bm]
        mean_r1_bb = float(np.mean([bm[m]["rate_retention_r1_over_r0"] for m in bb_models]))
        mean_fd_bb = float(np.mean([bm[m]["fd_dag_pass_rate"] for m in bb_models]))
        ema_bb = (
            f"{bm['CPGD-AT+EMA']['ER_conditional']*100:.1f} ({bm['CPGD-AT+EMA']['ER_all']*100:.1f})\\%"
            if "CPGD-AT+EMA" in bm
            else "--"
        )
        t5_lines.append(
            f"Tier-1 Offline & Direct Packet-Space BB & {bb100['n_extracted_flows']} & "
            f"100.0 / {mean_fd_bb*100:.1f} & {mean_r1_bb:.4f} & -- & "
            f"{bm['ProtoGuard']['ER_conditional']*100:.1f} ({bm['ProtoGuard']['ER_all']*100:.1f})\\% & "
            f"{bm['CPGD-AT']['ER_conditional']*100:.1f} ({bm['CPGD-AT']['ER_all']*100:.1f})\\% & "
            f"{ema_bb} & {bm['TRADES']['ER_conditional']*100:.1f} ({bm['TRADES']['ER_all']*100:.1f})\\% & "
            f"{bm['Undefended']['ER_conditional']*100:.1f} ({bm['Undefended']['ER_all']*100:.1f})\\% & -- \\\\"
        )
    mcn_al = t1.get("mcnemar_381_flows_aligned")
    mcn = t1.get("mcnemar_381_flows", {})
    mcn_note = ""
    if mcn_al:
        mdet = mcn_al["detection_state"]
        mjt = mcn_al["joint_realizable_evasion_J_over_T"]
        mcn_note = (
            f" Aligned 381-flow exact McNemar vs ProtoGuard — Detection state ($n_{{10}}/n_{{01}}$): "
            f"CPGD-AT ({mdet['ProtoGuard_vs_CPGD-AT']['pg_true_base_false_n10']}/{mdet['ProtoGuard_vs_CPGD-AT']['pg_false_base_true_n01']}, $p={mdet['ProtoGuard_vs_CPGD-AT']['exact_two_sided_p']:.4f}$), "
            f"CPGD-AT+EMA ({mdet['ProtoGuard_vs_CPGD-AT+EMA']['pg_true_base_false_n10']}/{mdet['ProtoGuard_vs_CPGD-AT+EMA']['pg_false_base_true_n01']}, $p={mdet['ProtoGuard_vs_CPGD-AT+EMA']['exact_two_sided_p']:.4f}$), "
            f"TRADES ($p={mdet['ProtoGuard_vs_TRADES']['exact_two_sided_p']:.2e}$); "
            f"Joint $J/T$ evasion ($n_{{10}}/n_{{01}}$): "
            f"CPGD-AT ({mjt['ProtoGuard_vs_CPGD-AT']['pg_true_base_false_n10']}/{mjt['ProtoGuard_vs_CPGD-AT']['pg_false_base_true_n01']}, $p={mjt['ProtoGuard_vs_CPGD-AT']['exact_two_sided_p']:.4f}$), "
            f"CPGD-AT+EMA ({mjt['ProtoGuard_vs_CPGD-AT+EMA']['pg_true_base_false_n10']}/{mjt['ProtoGuard_vs_CPGD-AT+EMA']['pg_false_base_true_n01']}, $p={mjt['ProtoGuard_vs_CPGD-AT+EMA']['exact_two_sided_p']:.4f}$)."
        )
    elif mcn:
        mcn_note = (
            f" Exact 381-flow McNemar vs ProtoGuard: CPGD-AT ($n_{{10}}={mcn['ProtoGuard_vs_CPGD-AT']['pg_det_and_base_ev_n10']}, n_{{01}}={mcn['ProtoGuard_vs_CPGD-AT']['pg_ev_and_base_det_n01']}, p={mcn['ProtoGuard_vs_CPGD-AT']['exact_two_sided_p']:.4f}$), "
            f"TRADES ($p={mcn['ProtoGuard_vs_TRADES']['exact_two_sided_p']:.2e}$), Undefended ($p={mcn['ProtoGuard_vs_Undefended']['exact_two_sided_p']:.2e}$)."
        )
    t5_lines.append("\\midrule")
    for atk, ad in t2["attacks"].items():
        for lv in ad["budget_levels"]:
            ev = lv["live_model_eval"]
            gap_pg = lv["live_minus_frozen_fenv_gap"].get("ProtoGuard", 0.0)
            pg_ci = ev["ProtoGuard"].get("wilson_ci95_er")
            pg_str = f"{ev['ProtoGuard']['evasion_rate']*100:.1f} [{pg_ci[0]*100:.1f},{pg_ci[1]*100:.1f}]\\%" if pg_ci else f"{ev['ProtoGuard']['evasion_rate']*100:.1f}\\%"
            if atk == "http_dos_hulk" and float(lv["delay_ms"]) > 0.0 and "delta_er_vs_0ms" in ev["ProtoGuard"]:
                pg_str += f" ({ev['ProtoGuard']['delta_er_vs_0ms']*100:+.1f}pp)"
            ema_t2 = f"{ev['CPGD-AT+EMA']['evasion_rate']*100:.1f}\\%" if "CPGD-AT+EMA" in ev else "--"
            atk_disp = t5_atk_map.get(atk, _tex_esc(atk))
            t5_lines.append(
                f"Tier-2 {atk_disp} & {lv['delay_ms']:.0f}ms / {lv['pad_bytes']}B & {lv['n_extracted_flows']} & "
                f"{lv['fd_dag_live_pass_rate']*100:.1f}\\% & {lv['rate_retention_r1_over_r0']:.4f} & "
                f"+{lv['duration_inflation']*100:.1f}\\% & "
                f"{pg_str} & {ev['CPGD-AT']['evasion_rate']*100:.1f}\\% & {ema_t2} & "
                f"{ev['TRADES']['evasion_rate']*100:.1f}\\% & {ev['Undefended']['evasion_rate']*100:.1f}\\% & "
                f"{gap_pg*100:+.1f}\\% \\\\"
            )
    n_manifest = len(t2.get("pcap_batch_manifest_sha256", []))
    t5_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}}",
            "\\vspace{2pt}",
            f"\\footnotesize\\textit{{Note:}} Tier-1 PCAP source: CIC-IDS2017 test split (Tue--Fri raw PCAPs, extractor commit \\texttt{{{_tex_esc(ext_meta['git_commit'][:7])}}}). Tier-1 reports joint realizable evasion $J/T$ (and $\\mathrm{{ER}}_{{\\mathrm{{cond}}}}$ ($\\mathrm{{ER}}_{{\\mathrm{{all}}}}$) for Direct Packet-Space BB);{adap_note}{mcn_note} Tier-2 captures 5 batches ($n\\ge 101$ flows/budget, SHA-256 manifested across {n_manifest} PCAPs) over live Linux dual-netns \\texttt{{veth0}}$\\leftrightarrow$\\texttt{{veth1}} with Wilson 95\\% CIs; inter-batch rate difference vs the independent 0ms batch is shown in parentheses for HTTP DoS Hulk, and the shared $16.7\\%$ (20/120) TCP PortScan baseline miss across all models stems from multi-packet \\texttt{{Dst Port}} $\\in\\{{80,443\\}}$ handshake probes (mean 3 fwd / 1 bwd pkts).",
            "\\end{table*}",
        ]
    )
    p = tables_dir / "table5_problem_space_tier1_tier2.tex"
    p.write_text("\n".join(t5_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 7. Table 6: RQ5 Pure HD-CAT Ablations (legacy v0.6 rows completely removed)
    t6_lines = [
        "% Auto-generated from results/logs/v07_hdcat_ablations.json and v08_hdcat_extreme_low_fpr.json",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{RQ5: HD-CAT Mechanism Ablations, Global vs Malicious-Subspace LA, and \\texttt{Dst Port} Masking Controls (CIC-IDS2017 and UNSW-NB15, $n=3$ Seeds 42--44, $0.1\\%$ Target FPR).}",
        "\\label{tab:rq5_ablations}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        "Variant & Clean Macro-F1 & Test FPR (\\%) & $\\mathrm{DR}_{\\mathrm{clean}}$ (\\%) & Min. Alert / Fine (\\%) & CAA $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & C-PGD$_{\\mathrm{sub}}$ $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & Union $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & Union$_{\\mathrm{micro}}$ $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & MoEvA2 (\\%) \\\\",
        "\\midrule",
    ]
    hd_p = PROJECT_ROOT / "results" / "logs" / "v07_hdcat_ablations.json"
    hd = json.loads(hd_p.read_text(encoding="utf-8"))
    hd_order = {
        "cic2017": ["HD_Full", "HD_No_LA", "HD_Global_LA", "HD_Uniform_Omega", "HD_No_EMA", "HD_No_DstPort", "CPGD-AT_No_DstPort", "CPGD-AT+EMA_No_DstPort"],
        "unsw_nb15": ["HD_Full", "HD_No_LA", "HD_Global_LA", "HD_Uniform_Omega", "HD_No_EMA"],
    }
    hd_disp_map = {
        "HD_Full": "HD-CAT (Full)",
        "HD_No_LA": "w/o LA",
        "HD_Global_LA": "Global $C$-Class LA",
        "HD_Uniform_Omega": "Uniform $\\Omega$",
        "HD_No_EMA": "w/o EMA",
        "HD_No_DstPort": "HD-CAT (w/o Dst Port)",
        "CPGD-AT_No_DstPort": "CPGD-AT (w/o Dst Port)",
        "CPGD-AT+EMA_No_DstPort": "CPGD-AT+EMA (w/o Dst Port)",
    }
    for ds_key, ds_lbl in (("cic2017", "CIC"), ("unsw_nb15", "UNSW")):
        for vname in hd_order[ds_key]:
            if vname not in hd["datasets"][ds_key]:
                continue
            vd = hd["datasets"][ds_key][vname]
            f0 = vd["fpr_0.1pct"]
            assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"]), f"HD {ds_key} {vname} Union_all violation"
            assert f0["union_er_cond"]["mean"] + 1e-12 >= max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"]), f"HD {ds_key} {vname} Union_cond violation"
            disp_lbl = f"{ds_lbl}: {hd_disp_map.get(vname, _tex_esc(vname))}"
            t6_lines.append(
                f"{disp_lbl} & {_fmt_ms(f0['clean_macro_f1'], 4)} & {_fmt_pct_ms(f0['test_fpr'], 3)} & "
                f"{_fmt_pct_ms(f0['DR_clean'], 2)} & "
                f"{_fmt_pct_ms(f0['minority_alert_recall'], 2)} / {_fmt_pct_ms(f0['minority_fine_recall'], 2)} & "
                f"{f0['caa_er_cond']['mean']*100:.2f} ({f0['caa_er_all']['mean']*100:.2f}) & "
                f"{f0['cpgd_sub_er_cond']['mean']*100:.2f} ({f0['cpgd_sub_er_all']['mean']*100:.2f}) & "
                f"{f0['union_er_cond']['mean']*100:.2f} ({f0['union_er_all']['mean']*100:.2f}) & "
                f"{_fmt_union_micro(f0)} & "
                f"{_fmt_pct_ms(f0['moeva2_er_all'], 2)} \\\\"
            )
        if ds_key == "cic2017":
            t6_lines.append("\\midrule")
    v08_ex_p = PROJECT_ROOT / "results" / "logs" / "v08_hdcat_extreme_low_fpr.json"
    ex_note = ""
    if v08_ex_p.exists():
        exd = json.loads(v08_ex_p.read_text(encoding="utf-8"))["variants"]
        hd_ci01 = exd["HD_Full"].get("seed42_count_and_ci95", {}).get("fpr_0.01pct", {})
        ci01_str = (
            f" (seed 42, FP={hd_ci01['test_fp']}/{hd_ci01['test_nb']:,}, exact 95\\% CI=[{hd_ci01['exact_binomial_ci95']['ci_low']*100:.4f}\\%, {hd_ci01['exact_binomial_ci95']['ci_high']*100:.4f}\\%])"
            if hd_ci01
            else ""
        )
        ex_note = (
            "\\vspace{2pt}\n"
            "\\footnotesize\\textit{Note:} CIC-IDS2017 extreme low-FPR ($0.01\\%$ / $0.005\\%$) Min. Alert Recall and C-PGD $\\mathrm{ER}_{\\mathrm{all}}$ ($n=3$ seeds 42--44, HD-CAT checkpoints): "
            f"HD-CAT (Full) ({exd['HD_Full']['fpr_0.01pct']['minority_alert_recall']['mean']*100:.2f}\\% / "
            f"{exd['HD_Full']['fpr_0.005pct']['minority_alert_recall']['mean']*100:.2f}\\%, "
            f"C-PGD@0.01\\%={exd['HD_Full']['fpr_0.01pct']['cpgd_er_all']['mean']*100:.2f}\\%{ci01_str}) vs "
            f"Global $C$-Class LA ({exd['HD_Global_LA']['fpr_0.01pct']['minority_alert_recall']['mean']*100:.2f}\\% / "
            f"{exd['HD_Global_LA']['fpr_0.005pct']['minority_alert_recall']['mean']*100:.2f}\\%, "
            f"C-PGD@0.01\\%={exd['HD_Global_LA']['fpr_0.01pct']['cpgd_er_all']['mean']*100:.2f}\\%), "
            f"CPGD-AT ({exd['CPGD-AT']['fpr_0.01pct']['minority_alert_recall']['mean']*100:.2f}\\% / "
            f"{exd['CPGD-AT']['fpr_0.005pct']['minority_alert_recall']['mean']*100:.2f}\\%, "
            f"C-PGD@0.01\\%={exd['CPGD-AT']['fpr_0.01pct']['cpgd_er_all']['mean']*100:.2f}\\%), and "
            f"CPGD-AT+EMA ({exd['CPGD-AT+EMA']['fpr_0.01pct']['minority_alert_recall']['mean']*100:.2f}\\% / "
            f"{exd['CPGD-AT+EMA']['fpr_0.005pct']['minority_alert_recall']['mean']*100:.2f}\\%, "
            f"C-PGD@0.01\\%={exd['CPGD-AT+EMA']['fpr_0.01pct']['cpgd_er_all']['mean']*100:.2f}\\%)."
        )
    t6_lines.extend(["\\bottomrule", "\\end{tabular}}"])
    if ex_note:
        t6_lines.append(ex_note)
    t6_lines.append("\\end{table*}")
    p = tables_dir / "table6_rq5_ablations.tex"
    p.write_text("\n".join(t6_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 8. Table 7: Cross-Year Drift & Runtime Overhead + LPCV
    t7_lines = [
        "% Auto-generated from cross_year_2017_to_2018.json, latency_overhead_cic2017.json, and lpcv_benign_rejection.json",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{RQ6: Cross-Year Drift (CIC-IDS2017 $\\to$ CSE-CIC-IDS2018, $n=5$) and Computational Overhead.}",
        "\\label{tab:rq6_cross_year_overhead}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccccc}",
        "\\toprule",
        "Defense & Coarse F1 (7-cls) & Frozen-17 FPR (\\%) & Frozen-17 DR (\\%) & Frozen-17 C-PGD ER (\\%) & Frozen-17 CAA ER (\\%) & Recal-18 FPR (\\%) & Recal-18 DR (\\%) & Params / Trees & Train (s) & CPU 1t (ms) / CPU 8t / GPU (kFPS) \\\\",
        "\\midrule",
    ]
    for m in METHODS_ORDER:
        dm = drift["methods"].get(m)
        lm = lat["models"][m]
        sz = lm["model_size"]
        sz_s = f"{sz['total_params']:,}" if sz["kind"] == "neural" else f"{sz['n_trees']} trees / {sz['n_leaves']} leaves"
        tr_s = f"{lm['train_seconds']:.1f}" if lm["train_seconds"] is not None else "--"
        cpu_ms = f"{lm['cpu_single_flow_omp1']['median_ms']:.3f}"
        c8_k = lm["cpu_batch_256_8threads"]["flows_per_sec"] / 1000.0
        fps_k = lm["batch_256_throughput"]["flows_per_sec"] / 1000.0
        gpu_tag = "CPU" if lm["batch_256_throughput"]["device"] != "cuda" else f"{fps_k:.1f}"
        if dm is None:
            t7_lines.append(
                f"{_tex_esc(m)} & -- & -- & -- & -- & -- & -- & -- & {sz_s} & {tr_s} & {cpu_ms} / {c8_k:.1f} / {gpu_tag} \\\\"
            )
        else:
            f17 = dm["frozen_2017_op"]
            r18 = dm["recal_2018_op"]
            t7_lines.append(
                f"{_tex_esc(m)} & {_fmt_ms(dm['coarse_macro_f1_shared7'], 4)} & {_fmt_pct_ms(f17['test_fpr'], 2)} & "
                f"{_fmt_pct_ms(f17['DR_clean'], 2)} & {_fmt_pct_ms(f17.get('cpgd_ER_all'), 2)} & "
                f"{_fmt_pct_ms(f17.get('caa_ER_all'), 2)} & {_fmt_pct_ms(r18['test_fpr'], 3)} & "
                f"{_fmt_pct_ms(r18['DR_clean'], 2)} & {sz_s} & {tr_s} & {cpu_ms} / {c8_k:.1f} / {gpu_tag} \\\\"
            )
    cic_rej = lpcv["cic2017_test_benign"]
    unsw_rej = lpcv["unsw_nb15_test_benign"]
    cfm_ov = lat.get("cicflowmeter_extraction_overhead") or {}
    cfm_note = (
        f" Locked CICFlowMeter extraction overhead: {cfm_ov['ms_per_flow']:.2f} ms/flow ({cfm_ov['flows_per_sec']:.1f} flows/s)."
        if cfm_ov
        else ""
    )
    t7_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}}",
            "\\vspace{2pt}",
            f"\\footnotesize\\textit{{Note:}} LPCV Benign Rejection: CIC-IDS2017={cic_rej['benign_rejection_rate']*100:.3f}\\% ({cic_rej['n_rejected']}/{cic_rej['n_benign_test']:,}); UNSW-NB15={unsw_rej['benign_rejection_rate']*100:.3f}\\% ({unsw_rej['n_rejected']}/{unsw_rej['n_benign_test']:,}).{cfm_note}",
            "\\end{table*}",
        ]
    )
    p = tables_dir / "table7_rq6_cross_year_and_overhead.tex"
    p.write_text("\n".join(t7_lines) + "\n", encoding="utf-8")
    written.append(p)

    # 9. Emit protoguard_macros.tex (single source of truth for paper prose)
    pg17 = main17["methods"]["ProtoGuard"]["fpr_0.1pct"]
    lg17 = main17["methods"]["LightGBM-Adv"]["fpr_0.1pct"]
    lg15 = main15["methods"]["LightGBM-Adv"]["fpr_0.1pct"]
    pg_cpu8 = lat["models"]["ProtoGuard"]["cpu_batch_256_8threads"]["flows_per_sec"]
    lg_cpu8 = lat["models"]["LightGBM-Adv"]["cpu_batch_256_8threads"]["flows_per_sec"]
    adap_macro_models = [m for m in ("ProtoGuard", "CPGD-AT", "CPGD-AT+EMA", "TRADES", "Undefended") if m in adap_c]
    adap_r1r0 = float(np.mean([adap_c[m]["rewriter_stats"]["rate_retention_r1_over_r0"] for m in adap_macro_models])) if adap_macro_models else 0.0
    adap_r1r0_pg = float(adap_c["ProtoGuard"]["rewriter_stats"]["rate_retention_r1_over_r0"]) if "ProtoGuard" in adap_c else 0.0
    ema17 = main17["methods"]["CPGD-AT+EMA"]["fpr_0.1pct"]
    ema15 = main15["methods"]["CPGD-AT+EMA"]["fpr_0.1pct"]
    macros = [
        "% Auto-generated ProtoGuard v0.9 (HD-CAT) LaTeX macros",
        f"\\newcommand{{\\PGCICCAACond}}{{{pg17['caa_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\PGCICCAAAll}}{{{pg17['caa_er_all']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\PGCICUnionCond}}{{{pg17['union_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\PGCICUnionAll}}{{{pg17['union_er_all']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\PGCICUnionMicroCond}}{{{pg17['union_er_cond_micro_pop']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\PGCICUnionMicroAll}}{{{pg17['union_er_all_micro_pop']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\PGUNSWUnionCond}}{{{main15['methods']['ProtoGuard']['fpr_0.1pct']['union_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\PGUNSWUnionMicroCond}}{{{main15['methods']['ProtoGuard']['fpr_0.1pct']['union_er_cond_micro_pop']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\CPGDATEMACICCAACond}}{{{ema17['caa_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\CPGDATEMACICUnionCond}}{{{ema17['union_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\CPGDATEMACICUnionMicroCond}}{{{ema17['union_er_cond_micro_pop']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\CPGDATEMAUNSWUnionCond}}{{{ema15['union_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\HDGlobalLACICFOne}}{{{hd['datasets']['cic2017']['HD_Global_LA']['fpr_0.1pct']['clean_macro_f1']['mean']:.4f}}}",
        f"\\newcommand{{\\HDNoDstPortCICUnionCond}}{{{hd['datasets']['cic2017']['HD_No_DstPort']['fpr_0.1pct']['union_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\CPGDATNoDstPortCICUnionCond}}{{{hd['datasets']['cic2017']['CPGD-AT_No_DstPort']['fpr_0.1pct']['union_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\CPGDATEMANoDstPortCICUnionCond}}{{{hd['datasets']['cic2017']['CPGD-AT+EMA_No_DstPort']['fpr_0.1pct']['union_er_cond']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeWBCICAll}}{{{lg17['tree_wb_er_all']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\TreeWBUNSWAll}}{{{lg15['tree_wb_er_all']['mean']*100:.2f}\\%}}",
        f"\\newcommand{{\\CPUSpeedupVsLGBM}}{{{pg_cpu8 / max(lg_cpu8, 1.0):.2f}\\times}}",
        f"\\newcommand{{\\CFMLatencyMs}}{{{cfm_ov.get('ms_per_flow', 0.0):.2f}~ms}}",
        f"\\newcommand{{\\TierOneAdaptiveRateRet}}{{{adap_r1r0:.4f}}}",
        f"\\newcommand{{\\TierOneAdaptiveRateRetPG}}{{{adap_r1r0_pg:.4f}}}",
    ]
    if mcn_al:
        mdet, mjt = mcn_al["detection_state"], mcn_al["joint_realizable_evasion_J_over_T"]
        macros.extend([
            f"\\newcommand{{\\TierOneAlignedMcNemarDetPGvsTRADES}}{{{mdet['ProtoGuard_vs_TRADES']['exact_two_sided_p']:.2e}}}",
            f"\\newcommand{{\\TierOneAlignedMcNemarDetPGvsCPGDAT}}{{{mdet['ProtoGuard_vs_CPGD-AT']['exact_two_sided_p']:.4f}}}",
            f"\\newcommand{{\\TierOneAlignedMcNemarDetPGvsEMA}}{{{mdet['ProtoGuard_vs_CPGD-AT+EMA']['exact_two_sided_p']:.4f}}}",
            f"\\newcommand{{\\TierOneAlignedMcNemarJtPGvsCPGDAT}}{{{mjt['ProtoGuard_vs_CPGD-AT']['exact_two_sided_p']:.4f}}}",
            f"\\newcommand{{\\TierOneAlignedMcNemarJtPGvsEMA}}{{{mjt['ProtoGuard_vs_CPGD-AT+EMA']['exact_two_sided_p']:.4f}}}",
        ])
    elif mcn:
        macros.append(f"\\newcommand{{\\TierOneMcNemarPGvsTRADES}}{{{mcn['ProtoGuard_vs_TRADES']['exact_two_sided_p']:.2e}}}")
        macros.append(f"\\newcommand{{\\TierOneMcNemarPGvsCPGDAT}}{{{mcn['ProtoGuard_vs_CPGD-AT']['exact_two_sided_p']:.4f}}}")
    if ciot is not None:
        ciot_methods = ["Undefended", "TRADES", "CPGD-AT", "CPGD-AT+EMA", "Feature-Masking", "LightGBM-Adv", "ProtoGuard"]
        for m in ciot_methods:
            f0 = ciot["methods"][m]["fpr_0.1pct"]
            if m == "LightGBM-Adv":
                assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["tree_wb_er_all"]["mean"], f0["moeva2_er_all"]["mean"])
                assert f0["union_er_cond"]["mean"] + 1e-12 >= max(f0["tree_wb_er_cond"]["mean"], f0["moeva2_er_cond"]["mean"])
            else:
                assert f0["union_er_all"]["mean"] + 1e-12 >= max(f0["caa_er_all"]["mean"], f0["cpgd_sub_er_all"]["mean"])
                assert f0["union_er_cond"]["mean"] + 1e-12 >= max(f0["caa_er_cond"]["mean"], f0["cpgd_sub_er_cond"]["mean"])
        ciot_lines = [
            "% Auto-generated from results/logs/main_ciciot2023_summary.json",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Modern IoT Generalization Benchmark on CIC-IoT-2023 (32 Window-Invariant Features, Target $0.1\\%$ FPR, $n=3$ Paired Seeds 42--44).}",
            "\\label{tab:main_ciciot2023}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccccccc}",
            "\\toprule",
            "Defense & Clean Macro-F1 & Test FPR (\\%) & $\\mathrm{DR}_{\\mathrm{clean}}$ (\\%) & Min. Recall (Alert / Fine \\%) & CAA/TreeWB $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & C-PGD$_{\\mathrm{sub}}$ $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & Union $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & Union$_{\\mathrm{micro}}$ $\\mathrm{ER}_{\\mathrm{cond}}$ ($\\mathrm{ER}_{\\mathrm{all}}$) & MoEvA2 $\\mathrm{ER}_{\\mathrm{cond}}$ (\\%) \\\\",
            "\\midrule",
        ]
        for m in ciot_methods:
            f0 = ciot["methods"][m]["fpr_0.1pct"]
            if m == "LightGBM-Adv":
                wb_s = f"{f0['tree_wb_er_cond']['mean']*100:.2f} ({f0['tree_wb_er_all']['mean']*100:.2f})"
                cp_s = "--"
            else:
                wb_s = f"{f0['caa_er_cond']['mean']*100:.2f} ({f0['caa_er_all']['mean']*100:.2f})"
                cp_s = f"{f0['cpgd_sub_er_cond']['mean']*100:.2f} ({f0['cpgd_sub_er_all']['mean']*100:.2f})"
            uni_s = f"{f0['union_er_cond']['mean']*100:.2f} ({f0['union_er_all']['mean']*100:.2f})"
            ciot_lines.append(
                f"{_tex_esc(m)} & {_fmt_ms(f0['clean_macro_f1'], 4)} & {_fmt_pct_ms(f0['test_fpr'], 3)} & "
                f"{_fmt_pct_ms(f0['DR_clean'], 2)} & {_fmt_pct_ms(f0['minority_alert_recall'], 2)} / {_fmt_pct_ms(f0['minority_fine_recall'], 2)} & "
                f"{wb_s} & {cp_s} & {uni_s} & {_fmt_union_micro(f0)} & {_fmt_pct_ms(f0['moeva2_er_cond'], 2)} \\\\"
            )
        lat_ciot = ciot.get("same_hw_cpu_latency_seed42", {})
        lat_note = ""
        if lat_ciot:
            pg_fps = lat_ciot["ProtoGuard"]["cpu_8t_b256"]["flows_per_sec"]
            lg_fps = lat_ciot["LightGBM-Adv"]["cpu_8t_b256"]["flows_per_sec"]
            ema_part = (
                f", CPGD-AT+EMA={lat_ciot['CPGD-AT+EMA']['cpu_8t_b256']['flows_per_sec']:,.0f} fps"
                if "CPGD-AT+EMA" in lat_ciot
                else ""
            )
            lat_note = f" Same-HW 8-thread CPU batch=256 throughput (seed 42, model inference only, excluding feature extraction): ProtoGuard={pg_fps:,.0f} fps{ema_part} vs LightGBM-Adv={lg_fps:,.0f} fps ({pg_fps/max(lg_fps,1):.2f}$\\times$)."
        ciot_lines.extend([
            "\\bottomrule",
            "\\end{tabular}}",
            "\\vspace{2pt}",
            f"\\footnotesize\\textit{{Note:}} 6 count-scaling columns (\\texttt{{packet\\_count}}, \\texttt{{total\\_sum}}, \\texttt{{*\\_count}}) removed to eliminate $W=10$ vs $W=100$ extractor leakage; Minority classes: \\texttt{{BruteForce}} and \\texttt{{Web}}.{lat_note}",
            "\\end{table*}",
        ])
        p_ciot = tables_dir / "table4d_main_ciciot2023.tex"
        p_ciot.write_text("\n".join(ciot_lines) + "\n", encoding="utf-8")
        written.append(p_ciot)
        pg_c = ciot["methods"]["ProtoGuard"]["fpr_0.1pct"]
        lg_c = ciot["methods"]["LightGBM-Adv"]["fpr_0.1pct"]
        macros.extend([
            f"\\newcommand{{\\PGCIoTCAACond}}{{{pg_c['caa_er_cond']['mean']*100:.2f}\\%}}",
            f"\\newcommand{{\\PGCIoTUnionCond}}{{{pg_c['union_er_cond']['mean']*100:.2f}\\%}}",
            f"\\newcommand{{\\TreeWBCIoTAll}}{{{lg_c['tree_wb_er_all']['mean']*100:.2f}\\%}}",
            f"\\newcommand{{\\PGCIoTUnionMicroCond}}{{{pg_c['union_er_cond_micro_pop']['mean']*100:.2f}\\%}}",
            f"\\newcommand{{\\PGCIoTMinFine}}{{{pg_c['minority_fine_recall']['mean']*100:.2f}\\%}}",
            f"\\newcommand{{\\CPGDATEMACIoTUnionCond}}{{{ciot['methods']['CPGD-AT+EMA']['fpr_0.1pct']['union_er_cond']['mean']*100:.2f}\\%}}",
        ])
    mp = tables_dir / "protoguard_macros.tex"
    mp.write_text("\n".join(macros) + "\n", encoding="utf-8")
    written.append(mp)

    # Zero unescaped underscores check outside math ($...$), \label{...}, and % comments
    import re
    for tex_p in written:
        for line_no, raw_ln in enumerate(tex_p.read_text(encoding="utf-8").splitlines(), 1):
            ln = raw_ln.strip()
            if not ln or ln.startswith("%") or ln.startswith("\\newcommand"):
                continue
            stripped = re.sub(r"\$[^$]*\$", "", ln)
            stripped = re.sub(r"\\label\{[^}]*\}", "", stripped)
            stripped = stripped.replace("\\_", "")
            if "_" in stripped:
                raise AssertionError(f"Unescaped underscore in {tex_p.name}:{line_no}: {raw_ln}")

    return written


def _save_fig(fig: plt.Figure, out_stem: Path) -> list[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_p = out_stem.with_suffix(".pdf")
    png_p = out_stem.with_suffix(".png")
    fig.savefig(pdf_p, bbox_inches="tight", dpi=300)
    fig.savefig(png_p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return [pdf_p, png_p]


def _generate_figures(figs_dir: Path) -> list[Path]:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    written: list[Path] = []

    main17 = _load_json("results/logs/main_cic2017_summary.json")
    main15 = _load_json("results/logs/main_unsw_nb15_summary.json")
    rq3 = _load_json("results/logs/rq3_diagnostics_cic2017.json")
    cost = _load_json("results/logs/evasion_cost_curves_cic2017.json")
    t2 = _load_json("results/logs/tier2_testbed_results.json")
    sh = _load_json("results/logs/shap_attribution_cic2017.json")

    # Fig 3: RQ2 Low-FPR Trade-off & Minority Recall
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    palette = sns.color_palette("tab10", len(METHODS_ORDER))
    label_offsets = {
        "LightGBM-Adv": (16, 4),
        "ProtoGuard": (18, 20),
        "Feature-Masking": (16, 2),
        "CPGD-AT": (36, -12),
        "CPGD-AT+EMA": (22, -28),
        "Undefended": (-68, 10),
        "DAE": (-58, 18),
        "CFA": (-58, -2),
        "TRADES": (-68, -22),
    }
    for i, m in enumerate(METHODS_ORDER):
        f17 = main17["methods"][m]["fpr_0.1pct"]
        f15 = main15["methods"][m]["fpr_0.1pct"]
        er17 = (f17["tree_wb_er_cond"]["mean"] if m == "LightGBM-Adv" else f17["caa_er_cond"]["mean"]) * 100.0
        er15 = (f15["tree_wb_er_cond"]["mean"] if m == "LightGBM-Adv" else f15["caa_er_cond"]["mean"]) * 100.0
        ax1.scatter(er17, f17["clean_macro_f1"]["mean"], color=palette[i], marker="o", s=90)
        ax1.scatter(er15, f15["clean_macro_f1"]["mean"], color=palette[i], marker="^", s=85)
        dx, dy = label_offsets.get(m, (6, 4))
        ax1.annotate(
            m,
            (er17, f17["clean_macro_f1"]["mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.75, "shrinkA": 0, "shrinkB": 3},
        )
    ax1.scatter([], [], color="gray", marker="o", label="CIC-IDS2017")
    ax1.scatter([], [], color="gray", marker="^", label="UNSW-NB15")
    ax1.set_xlim(-6, 106)
    ax1.set_ylim(0.30, 0.99)
    ax1.set_xlabel("Adversarial Evasion Rate at 0.1% FPR (%) [Lower Better]")
    ax1.set_ylabel("Clean Macro-F1 [Higher Better]")
    ax1.set_title("(a) Clean Macro-F1 vs Evasion Pareto (0.1% FPR)")
    ax1.legend(loc="center", bbox_to_anchor=(0.48, 0.56), fontsize=8)

    x_pos = np.arange(len(METHODS_ORDER))
    w = 0.36
    min_a = [main17["methods"][m]["fpr_0.1pct"]["minority_alert_recall"]["mean"] * 100.0 for m in METHODS_ORDER]
    min_f = [main17["methods"][m]["fpr_0.1pct"]["minority_fine_recall"]["mean"] * 100.0 for m in METHODS_ORDER]
    ax2.bar(x_pos - w / 2, min_a, w, label="Minority Alert Recall (%)", color="#4C72B0")
    ax2.bar(x_pos + w / 2, min_f, w, label="Minority Fine Recall (%)", color="#DD8452")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(METHODS_ORDER, rotation=30, ha="right", fontsize=8)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Recall (%)")
    ax2.set_title("(b) CIC-IDS2017 Rare Attack Recall at 0.1% FPR")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    written.extend(_save_fig(fig, figs_dir / "fig3_rq2_lowfpr_and_minority"))

    # Fig 4: RQ3 Adaptive Diagnostics
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 9.2))
    d1 = rq3["diag1_10restart_50step_convergence"]
    for key, lbl, col in (("ResNet1D_ProtoGuard", "ProtoGuard", "#1f77b4"), ("ResNet1D_CPGD-AT", "CPGD-AT", "#ff7f0e")):
        rc = d1[key]["restart_cumulative_curve"]
        ax1.plot([x["restarts"] for x in rc], [x["ER_all"] * 100.0 for x in rc], marker="o", label=lbl, color=col)
    ax1.set_xlabel("Random Restarts (50 Steps Each)")
    ax1.set_ylabel("Cumulative C-PGD ER_all (%)")
    ax1.set_title("(a) 10-Restart 50-Step C-PGD Convergence")
    ax1.legend(fontsize=8)

    d2 = rq3["diag2_nested_budget_monotonicity"]
    for key, lbl, col in (("ResNet1D_ProtoGuard", "ProtoGuard (Raw)", "#1f77b4"), ("ResNet1D_CPGD-AT", "CPGD-AT (Raw)", "#ff7f0e")):
        lv = d2[key]["levels"]
        ax2.plot([x["budget_scale"] for x in lv], [x["raw_ER_all"] * 100.0 for x in lv], marker="s", label=lbl, color=col)
    ax2.set_xlabel("Physical Budget Scale Multiplier")
    ax2.set_ylabel("ER_all (%)")
    ax2.set_title("(b) 5-Level Nested Physical Budget Monotonicity")
    ax2.legend(fontsize=8)

    d3 = rq3["diag3_whitebox_vs_score_bb"]["ResNet1D_ProtoGuard_seed42"]
    wb_labels = ["C-PGD\n(Main MS)", "C-PGD\n(50x10 SS)", "CAA\n(WB)", "Union\n(All WB)", "MoEvA2\n(Score-BB)"]
    wb_vals = [
        d3["cpgd_20x1_from_main"] * 100.0,
        d3["cpgd_50x10_strong"] * 100.0,
        d3["caa_ER_all"] * 100.0,
        d3["union_strong_wb_ER_all"] * 100.0,
        d3["moeva2_score_bb_ER_all"] * 100.0,
    ]
    ax3.bar(wb_labels, wb_vals, color=["#4c72b0", "#4c72b0", "#4c72b0", "#2ca02c", "#d62728"])
    ax3.set_ylabel("ER_all (%)")
    ax3.set_title("(c) White-Box vs Score-BB Sanity Check (ProtoGuard)")

    tm = rq3["diag4_cross_architecture_transfer"]
    src_names = list(tm.keys())
    tgt_names = list(next(iter(tm.values())).keys())
    src_disp_map = {
        "CPGD50x10(ResNet1D_ProtoGuard)": "CPGD (ResNet-PG)",
        "CAA(ResNet1D_ProtoGuard)": "CAA (ResNet-PG)",
        "CPGD50x10(MLP_ProtoGuard)": "CPGD (MLP-PG)",
        "CPGD50x10(FTTransformer)": "CPGD (FT-Trans.)",
    }
    tgt_disp_map = {
        "ResNet1D_Undefended": "ResNet (Undef.)",
        "ResNet1D_TRADES": "ResNet (TRADES)",
        "ResNet1D_CPGD-AT": "ResNet (CPGD-AT)",
        "ResNet1D_ProtoGuard": "ResNet (PG)",
        "MLP_ProtoGuard": "MLP (PG)",
        "FTTransformer": "FT-Trans.",
    }
    mat = np.array([[tm[s][t]["ER_all"] * 100.0 for t in tgt_names] for s in src_names])
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=[tgt_disp_map.get(t, t) for t in tgt_names],
        yticklabels=[src_disp_map.get(s, s) for s in src_names],
        ax=ax4,
    )
    ax4.set_title("(d) Cross-Architecture Transfer $\\mathrm{ER}_{\\mathrm{all}}$ (%)")
    ax4.tick_params(axis="x", rotation=25, labelsize=8)
    ax4.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    written.extend(_save_fig(fig, figs_dir / "fig4_rq3_adaptive_diagnostics"))

    # Fig 5: Evasion Cost Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for m_name, md in cost["methods"].items():
        lv = md["levels"]
        ax1.plot([x["budget_scale"] for x in lv], [x["ER_all"] * 100.0 for x in lv], marker="o", label=m_name)
    ax1.axhline(50.0, color="gray", linestyle="--", linewidth=1.0, label="50% Evasion Threshold")
    ax1.set_xlabel("Physical Budget Scale (CIC-IDS2017 Feature Space)")
    ax1.set_ylabel("Adversarial ER_all (%)")
    ax1.set_title("(a) Physical Budget Escalation vs Evasion Rate")
    ax1.legend(fontsize=8)

    atk_disp_map = {
        "http_dos_hulk": "HTTP DoS Hulk",
        "tcp_portscan": "TCP PortScan",
        "ftp_bruteforce": "FTP BruteForce",
    }
    for atk, ad in t2["attacks"].items():
        lv = ad["budget_levels"]
        ax2.plot([x["delay_ms"] for x in lv], [x["rate_retention_r1_over_r0"] * 100.0 for x in lv], marker="^", label=atk_disp_map.get(atk, atk))
    ax2.set_xlabel("Injected Packet Delay (ms)")
    ax2.set_ylabel("Effective Attack Rate Retention r1/r0 (%)")
    ax2.set_title("(b) Live Tier-2 Linux Kernel Effective Rate Cost")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    written.extend(_save_fig(fig, figs_dir / "fig5_rq4_evasion_cost_curves"))

    # Fig 6: RQ7 SHAP Attribution Shift
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    sh_methods = ["Undefended", "TRADES", "CPGD-AT", "ProtoGuard"]
    groups = ["immutable", "env", "action_monotonic", "action_shape", "deterministic_dep"]
    group_labels = ["Immutable", "Responder / Env", "Action Primitives", "Action Shape", "Deterministic Dep."]
    g_colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3", "#ccb974"]
    bottom = np.zeros(len(sh_methods))
    for gk, glbl, gc in zip(groups, group_labels, g_colors):
        vals = np.array([sh["methods"][m]["group_shares"][gk] * 100.0 for m in sh_methods])
        ax1.bar(sh_methods, vals, bottom=bottom, label=glbl, color=gc)
        bottom += vals
    ax1.set_ylabel("Mean |SHAP| Share (%)")
    ax1.set_title("(a) FD-DAG Node-Group Attribution Share")
    ax1.legend(loc="upper right", fontsize=8)

    # Top-10 features by max mean_abs_shap across Undefended & ProtoGuard
    ug = sh["methods"]["Undefended"]["all_features_mean_abs_shap"]
    pg = sh["methods"]["ProtoGuard"]["all_features_mean_abs_shap"]
    tg = sh["methods"]["TRADES"]["all_features_mean_abs_shap"]
    feats = sorted(ug.keys(), key=lambda f: max(ug[f], pg[f], tg[f]), reverse=True)[:10]
    y_pos = np.arange(len(feats))
    h = 0.25
    ax2.barh(y_pos - h, [ug[f] for f in feats], h, label="Undefended")
    ax2.barh(y_pos, [tg[f] for f in feats], h, label="TRADES")
    ax2.barh(y_pos + h, [pg[f] for f in feats], h, label="ProtoGuard")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feats, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean |SHAP| Magnitude")
    ax2.set_title("(b) Top-10 Feature Attribution Shift")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    written.extend(_save_fig(fig, figs_dir / "fig6_rq7_shap_attribution_shift"))

    # Fig 7: UNSW-NB15 Continuous Matched Actual-Test-FPR Operating Curves (v0.8)
    unsw_curves_p = PROJECT_ROOT / "results" / "logs" / "v08_unsw_matched_fpr_curves.json"
    if unsw_curves_p.exists():
        uc = _load_json("results/logs/v08_unsw_matched_fpr_curves.json")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        style_map = {
            "ProtoGuard": ("#1f77b4", "o", "-"),
            "CPGD-AT": ("#ff7f0e", "s", "--"),
            "CPGD-AT+EMA": ("#2ca02c", "^", "-."),
        }
        for m_name, (col, mk, ls) in style_map.items():
            lvs = uc["methods"][m_name]
            xs = np.array([lv["actual_test_fpr"]["mean"] * 100.0 for lv in lvs])
            minf_m = np.array([lv["minority_fine_recall"]["mean"] * 100.0 for lv in lvs])
            minf_s = np.array([lv["minority_fine_recall"]["std"] * 100.0 for lv in lvs])
            uc_m = np.array([lv["union_er_cond"]["mean"] * 100.0 for lv in lvs])
            uc_s = np.array([lv["union_er_cond"]["std"] * 100.0 for lv in lvs])
            ax1.plot(xs, minf_m, marker=mk, linestyle=ls, color=col, linewidth=2.0, label=m_name)
            ax1.fill_between(xs, np.maximum(0.0, minf_m - minf_s), minf_m + minf_s, color=col, alpha=0.14)
            ax2.plot(xs, uc_m, marker=mk, linestyle=ls, color=col, linewidth=2.0, label=m_name)
            ax2.fill_between(xs, np.maximum(0.0, uc_m - uc_s), uc_m + uc_s, color=col, alpha=0.14)
        ax1.set_xlabel("Actual Test FPR (%)")
        ax1.set_ylabel("Minority Fine Recall (%) [Higher Better]")
        ax1.set_title("(a) UNSW-NB15 Minority Fine Recall at Matched FPR")
        ax1.legend(loc="best", fontsize=9)
        ax2.set_xlabel("Actual Test FPR (%)")
        ax2.set_ylabel("Union Conditional Evasion ER_cond (%) [Lower Better]")
        ax2.set_title("(b) UNSW-NB15 Union ER_cond at Matched FPR")
        ax2.legend(loc="best", fontsize=9)
        fig.tight_layout()
        written.extend(_save_fig(fig, figs_dir / "fig7_unsw_matched_fpr_curves"))

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LaTeX tables and vector figures for ProtoGuard.")
    parser.add_argument("--tables-dir", default=str(PROJECT_ROOT / "results" / "tables"))
    parser.add_argument("--figs-dir", default=str(PROJECT_ROOT / "results" / "figures"))
    args = parser.parse_args()

    tabs = _generate_tables(Path(args.tables_dir))
    figs = _generate_figures(Path(args.figs_dir))
    print(f"Generated {len(tabs)} LaTeX tables:")
    for t in tabs:
        print(f"  {t} ({t.stat().st_size} bytes)")
    print(f"Generated {len(figs)} figure files:")
    for f in figs:
        print(f"  {f} ({f.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
