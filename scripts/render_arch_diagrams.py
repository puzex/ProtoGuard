"""Render Fig. 1 (FD-DAG v4 pipeline) and Fig. 2 (HD-CAT architecture) as crisp 300-DPI PNGs."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = Path(__file__).resolve().parents[1] / "paper" / "figures"


def _draw_box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", lw=1.2, fs=8.5, bold_first=False, ls="-"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(box)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        # Render first line bold slightly higher, remaining lines regular below
        cy = y + h / 2.0
        step = h / (len(lines) + 0.8)
        top_y = cy + step * (len(lines) - 1) / 2.0
        ax.text(x + w / 2.0, top_y, lines[0], ha="center", va="center", fontsize=fs, fontweight="bold", zorder=4, fontfamily="DejaVu Sans")
        for idx, ln in enumerate(lines[1:], 1):
            ax.text(x + w / 2.0, top_y - idx * step, ln, ha="center", va="center", fontsize=fs - 0.9, zorder=4, fontfamily="DejaVu Sans")
    else:
        ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold_first else "normal", zorder=4, fontfamily="DejaVu Sans")


def _arrow(ax, x1, y1, x2, y2, ls="-", color="#333333"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        linewidth=1.2, linestyle=ls, color=color, zorder=5,
    )
    ax.add_patch(arr)


def render_fig1() -> Path:
    plt.rcParams["mathtext.fontset"] = "stix"
    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Left column: Raw packet trace & Locked extractor
    _draw_box(ax, 0.25, 3.35, 2.25, 1.05, "Raw Packet Trace $P$\nAttacker $\\mathcal{T}_{\\mathrm{phys}}(P; \\mathcal{B})$", fc="#F2F4F7", ec="#344054", fs=9.0, bold_first=True)
    _draw_box(ax, 0.25, 1.65, 2.25, 1.15, "Locked Extractor $\\phi$\nCICFlowMeter 55f60ad\nArgus/Bro | DPKT-32", fc="#F2F4F7", ec="#344054", fs=9.0, bold_first=True)

    # Dashed group box for FD-DAG v4
    grp = FancyBboxPatch(
        (2.90, 1.55), 6.25, 3.15,
        boxstyle="round,pad=0.05,rounding_size=0.08",
        facecolor="#FAFAFC", edgecolor="#667085", linewidth=1.1, linestyle="--", zorder=1,
    )
    ax.add_patch(grp)
    ax.text(6.02, 4.90, r"Extractor-Matched FD-DAG v4 Topological Constraint Set $\mathcal{C}_{\mathrm{FD\text{-}DAG}}(x)$", ha="center", va="center", fontsize=9.5, fontweight="bold", fontfamily="DejaVu Sans")

    # Middle 3 node groups
    _draw_box(ax, 3.10, 3.72, 2.85, 0.80, "$\\mathcal{F}_{\\mathrm{imm}}$ (Immutable)\nProto, Dst Port, Flags ($\\Delta = 0$)", fc="#EBF3FE", ec="#1D4ED8", fs=8.5, bold_first=True)
    _draw_box(ax, 3.10, 2.72, 2.85, 0.80, "$\\mathcal{F}_{\\mathrm{env}}$ (Responder / Env)\nBwd Pkts/Bytes/IAT, TTL ($\\Delta = 0$)", fc="#E6F7F5", ec="#0F766E", fs=8.5, bold_first=True)
    _draw_box(ax, 3.10, 1.68, 2.85, 0.86, "$\\mathcal{F}_{\\mathrm{act}}^+ \\cup \\mathcal{F}_{\\mathrm{act}}^{\\mathrm{shape}}$ (Primitives)\nFwd Pkts/Bytes/Dur $\\geq 0$, 4B Hdr\nMin/Max/Std (Sample BD Bound)", fc="#FFF4E5", ec="#C2410C", fs=8.2, bold_first=True)

    # Deterministic dependents
    _draw_box(ax, 6.45, 2.30, 2.45, 1.65, "$\\mathcal{F}_{\\mathrm{dep}}^{\\mathrm{det}}$ (Deterministic)\nRates, Means, Variances,\nRatios, Subflows, Bulk\nZero-Dur Placeholders", fc="#F5EEFE", ec="#6D28D9", fs=8.5, bold_first=True)

    # Repair operator
    _draw_box(ax, 9.55, 2.48, 2.40, 1.30, "$O(1)$-Pass Repair $\\Pi_{\\mathcal{F}}$\nDifferentiable STE\n100% FD-DAG Pass", fc="#ECFDF3", ec="#15803D", fs=9.0, bold_first=True)

    # Bottom verification loop
    _draw_box(
        ax, 3.25, 0.22, 6.80, 1.05,
        "Two-Tier Problem-Space Verification Closure\n"
        "Tier-1: Scapy PCAP Rewriting (381 Flows + 100 Direct BB) $\\rightarrow$ Re-Extract $\\phi(P')$\n"
        "Tier-2: Live Linux Dual-Netns (veth0 $\\leftrightarrow$ veth1, 75 SHA-256 PCAPs, Live $\\mathcal{F}_{\\mathrm{env}}$)",
        fc="#FEFCE8", ec="#B45309", fs=8.6, bold_first=True,
    )

    # Arrows
    _arrow(ax, 1.375, 3.35, 1.375, 2.82)
    _arrow(ax, 2.50, 2.22, 3.08, 4.12)
    _arrow(ax, 2.50, 2.22, 3.08, 3.12)
    _arrow(ax, 2.50, 2.22, 3.08, 2.11)

    _arrow(ax, 5.95, 4.12, 6.43, 3.45)
    _arrow(ax, 5.95, 3.12, 6.43, 3.12)
    _arrow(ax, 5.95, 2.11, 6.43, 2.75)

    _arrow(ax, 8.90, 3.12, 9.53, 3.12)
    _arrow(ax, 10.75, 2.48, 10.07, 0.75, ls="--", color="#555555")
    _arrow(ax, 3.25, 0.75, 1.375, 1.63, ls="--", color="#555555")

    out = FIG_DIR / "fig1_fddag_pipeline.png"
    fig.savefig(out, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    return out


def render_fig2() -> Path:
    plt.rcParams["mathtext.fontset"] = "stix"
    fig, ax = plt.subplots(figsize=(12.2, 4.3), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    # Left: Clean flow & Inner search
    _draw_box(ax, 0.25, 2.65, 2.20, 1.05, "Physical Flow $x$\nClean $(x, y)$", fc="#F2F4F7", ec="#344054", fs=9.0, bold_first=True)
    _draw_box(ax, 0.25, 0.65, 2.20, 1.30, "Inner Multi-Scale\nC-PGD ($K=5$)\n$\\max_{x'\\in\\mathcal{C}} u(x') + \\alpha_{\\mathrm{in}}\\mathcal{L}_{\\mathrm{CE}}^{\\mathcal{M}}$", fc="#FEF2F2", ec="#B91C1C", fs=8.8, bold_first=True)

    # Backbone
    _draw_box(ax, 3.00, 1.30, 2.45, 1.75, "Single Backbone $f_\\theta$\nLayer-0 FixedAffineNorm\nResNet-1D (424k Params)\nLogits $z(x) = [z_b, z_{\\mathcal{M}}]$", fc="#EFF6FF", ec="#1D4ED8", fs=8.8, bold_first=True)

    # Decoupled branches
    _draw_box(
        ax, 6.00, 2.35, 3.45, 1.55,
        "Branch 1: Binary Alert Margin $u_\\theta(x)$\n"
        "$u_\\theta(x) = z_b(x) - \\log\\sum_{j\\in\\mathcal{M}} e^{z_j(x)}$\n"
        "Benign: $\\zeta(-u_\\theta(x))$  |  Mal: $\\Omega_y\\zeta(u_\\theta(x^{\\mathrm{adv}}))$\n"
        "Floor-Bounded $\\Omega_y = \\mathrm{clip}(1 + \\eta\\log(\\bar{n}_{\\mathcal{M}}/n_y), 1, 2)$",
        fc="#EBF3FE", ec="#1D4ED8", fs=8.3, bold_first=True,
    )
    _draw_box(
        ax, 6.00, 0.40, 3.45, 1.55,
        "Branch 2: Malicious Subspace $\\mathcal{M}$ Only\n"
        "$\\mathcal{L}_{\\mathrm{LA}}^{\\mathcal{M}}(z, y)$ with $+\\tau_{\\mathrm{LA}}\\log \\tilde{\\pi}_j$ ($\\forall j\\in\\mathcal{M}$)\n"
        "$\\frac{\\lambda_{\\mathrm{fine}}}{2}[\\mathcal{L}_{\\mathrm{LA}}^{\\mathcal{M}}(z(x), y) + \\mathcal{L}_{\\mathrm{LA}}^{\\mathcal{M}}(z(x^{\\mathrm{adv}}), y)]$\n"
        "Zero Prior Shift Across Benign Boundary",
        fc="#FFF4E5", ec="#C2410C", fs=8.3, bold_first=True,
    )

    # EMA & Calibration
    _draw_box(
        ax, 9.95, 1.25, 2.05, 1.85,
        "Inference & Calib.\nFP32 EMA ($\\mu=0.995$)\n$s(x)=\\sigma(-u(x)) \\geq \\tau_\\alpha$\nExact Clopper-Pearson\n0.304 ms/flow (1t CPU)",
        fc="#ECFDF3", ec="#15803D", fs=8.5, bold_first=True,
    )

    # Arrows
    _arrow(ax, 1.35, 2.65, 1.35, 1.97)
    _arrow(ax, 2.45, 3.15, 2.98, 2.45)
    _arrow(ax, 2.45, 1.30, 2.98, 1.85)
    _arrow(ax, 5.45, 2.40, 5.98, 3.12)
    _arrow(ax, 5.45, 1.95, 5.98, 1.18)
    _arrow(ax, 9.45, 3.12, 9.93, 2.45)
    _arrow(ax, 9.45, 1.18, 9.93, 1.85)

    out = FIG_DIR / "fig2_hdcat_architecture.png"
    fig.savefig(out, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = render_fig1()
    p2 = render_fig2()
    print("Generated:", p1, p2)
