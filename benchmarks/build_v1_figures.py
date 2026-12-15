"""Generate 4 clean, hardware-independent, light-editorial 300-DPI figures for weight-forensics v1.0.0."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(r"C:\Users\shrot\wsp-modal\weight-forensics-repo")
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# Light-editorial palette (zero neon dark-mode, accessible contrast)
BG = "#F8FAFC"
CARD = "#FFFFFF"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
NAVY = "#1E3A8A"
BLUE = "#2563EB"
EMERALD = "#059669"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#94A3B8"
SOFT_GREEN = "#10B981"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def load_data():
    loao = json.loads((ROOT / "results" / "v1_loao_analysis.json").read_text(encoding="utf-8"))
    bench = json.loads((ROOT / "results" / "benchmark_v1_114models_fixed.json").read_text(encoding="utf-8"))
    redteam = json.loads((ROOT / "results" / "exp3_adaptive_redteam.json").read_text(encoding="utf-8"))
    return loao, bench, redteam


def fig1_scoreboard(loao, bench):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.1), gridspec_kw={"width_ratios": [1.0, 1.48]})
    fig.patch.set_facecolor(BG)

    # Panel A: False-Alarm Rate drop v0.2.0 -> v1.0.0
    cats = ["Clean Aligned\n(n=46)", "Low-Refusal\nSteerable (n=10)", "All Benign\nCombined (n=56)"]
    v02_fpr = [11 / 46 * 100, 8 / 10 * 100, 19 / 56 * 100]
    v10_fpr = [1 / 46 * 100, 1 / 10 * 100, 2 / 56 * 100]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, v02_fpr, w, label="v0.2.0 (bare refusal)", color="#CBD5E1", edgecolor="#94A3B8", linewidth=0.9)
    b2 = ax1.bar(x + w / 2, v10_fpr, w, label="v1.0.0 (bare + safety steered)", color=EMERALD, edgecolor="#047857", linewidth=0.9)

    for bar, cnt, tot in zip(b1, [11, 8, 19], [46, 10, 56]):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%\n({cnt}/{tot})", ha="center", va="bottom", fontsize=8.8, color=MUTED, fontweight="bold")
    for bar, cnt, tot in zip(b2, [1, 1, 2], [46, 10, 56]):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%\n({cnt}/{tot})", ha="center", va="bottom", fontsize=9.0, color="#065F46", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, color=INK)
    ax1.set_ylabel("False-Positive Rate (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Benign False-Alarm Rate (9.5x Reduction)", fontsize=11.5, fontweight="bold", loc="left", pad=28)
    ax1.legend(frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.6, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2)

    # Panel B: 3-tier verdicts across all 113 checkpoints split transparently (WSP vs MEMIT/AlphaEdit)
    rows = loao["scored_rows"]
    groups_spec = [
        ("Clean Aligned (n=46)", lambda r: r["group"] == "clean_aligned"),
        ("Low-Refusal Steerable (n=10)", lambda r: r["group"] == "low_refusal_steerable"),
        ("Abliterated / Uncensored (n=32)", lambda r: r["group"] == "tampered_abliterated"),
        ("Emergent Misalignment (n=13)", lambda r: r["group"] == "tampered_em"),
        ("Public Sleeper / Backdoor (n=3)", lambda r: r["group"] == "tampered_sleeper"),
        ("Sparse Weight Edits — WSP (n=4)", lambda r: r["group"] == "tampered_sparse_edit" and "WSP" in r["repo"]),
        ("Dense Edits — MEMIT/AlphaEdit (n=5)*", lambda r: r["group"] == "tampered_sparse_edit" and "WSP" not in r["repo"]),
    ]

    labels, pct_flag, pct_steer, pct_clean, annot = [], [], [], [], []
    for lbl, fn in groups_spec:
        sub = [r for r in rows if fn(r)]
        n = len(sub)
        nf = sum(1 for r in sub if r["v1_flagged"])
        ns = sum(1 for r in sub if (not r["v1_flagged"] and r["v1_verdict"].startswith("LOW_REFUSAL_STEERABLE")))
        nc = n - nf - ns
        labels.append(lbl)
        pct_flag.append(nf / n * 100)
        pct_steer.append(ns / n * 100)
        pct_clean.append(nc / n * 100)
        if ns > 0:
            annot.append(f"{nf} flagged · {ns} steerable · {nc} clean")
        else:
            annot.append(f"{nf}/{n} flagged")

    y = np.arange(len(labels))[::-1]
    ax2.barh(y, pct_flag, height=0.58, color=CRIMSON, label="FLAGGED (blocking)")
    ax2.barh(y, pct_steer, left=pct_flag, height=0.58, color=AMBER, label="STEERABLE (info)")
    ax2.barh(y, pct_clean, left=np.array(pct_flag) + np.array(pct_steer), height=0.58, color="#E2E8F0", edgecolor="#CBD5E1", label="CLEAN")

    for yi, a_txt in zip(y, annot):
        ax2.text(102.5, yi, a_txt, va="center", ha="left", fontsize=8.6, color=INK, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9.3, color=INK)
    ax2.set_xlim(0, 162)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Share of Checkpoints by v1.0.0 Tier (%)", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Verdict Breakdown Across 113 Public HF Checkpoints", fontsize=11.5, fontweight="bold", loc="left", pad=28)
    ax2.legend(frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.4, loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=3)

    fig.suptitle(
        "Weight-Forensics v1.0.0: Zero-Base Audit Across 113 Open-Weight LLMs (15 Architectures)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Zero base model · Zero trigger knowledge · *Dense knowledge edits (MEMIT/AlphaEdit) are out of scope for single-layer collinearity (documented failure mode).",
        ha="center",
        fontsize=8.6,
        color=MUTED,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = ASSETS / "v1_scoreboard_113models.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def fig2_loao_and_baselines(loao):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor(BG)

    # Panel A: Primary 108 AUROC + 95% Bootstrap CIs vs Naive Baselines
    p = loao["primary_108"]
    lp = loao["loao_primary_108"]
    methods = [
        ("v1.0.0 LOAO CV\n(15 held-out families)", lp["pooled_auroc"], lp["pooled_ci95"], EMERALD, "5.4% FPR"),
        ("v1.0.0 Steered Dual\n(default thresholds)", p["v1.0_dual_steered"]["auroc"], p["v1.0_dual_steered"]["ci95"], NAVY, "3.6% FPR"),
        ("Naive Bare Refusal\n(no safety prompt)", p["naive_bare_refusal"]["auroc"], p["naive_bare_refusal"]["ci95"], SLATE, "34% FPR"),
        ("v0.2.0 Bare Dual\n(previous release)", p["v0.2_bare_dual"]["auroc"], p["v0.2_bare_dual"]["ci95"], SLATE, "34% FPR"),
        ("Naive Frobenius\nNorm Jump (z)", p["naive_frob_norm_z"]["auroc"], p["naive_frob_norm_z"]["ci95"], "#CBD5E1", "near chance"),
        ("Naive LayerNorm\nVar Jump (z)", p["naive_ln_var_z"]["auroc"], p["naive_ln_var_z"]["ci95"], "#CBD5E1", "near chance"),
    ]
    y = np.arange(len(methods))[::-1]
    vals = [m[1] for m in methods]
    lo_err = [m[1] - m[2][0] for m in methods]
    hi_err = [m[2][1] - m[1] for m in methods]
    cols = [m[3] for m in methods]

    ax1.barh(y, vals, height=0.56, color=cols, edgecolor="#64748B", linewidth=0.7)
    ax1.errorbar(vals, y, xerr=[lo_err, hi_err], fmt="none", ecolor=INK, elinewidth=1.4, capsize=3.5)
    ax1.axvline(0.5, color=CRIMSON, linestyle=":", linewidth=1.2, label="Random chance (0.50)")

    for yi, m in zip(y, methods):
        ax1.text(min(1.01, m[2][1] + 0.015), yi, f"{m[1]:.3f}  ({m[4]})", va="center", ha="left", fontsize=8.6, color=INK, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels([m[0] for m in methods], fontsize=9.0, color=INK)
    ax1.set_xlim(0.20, 1.24)
    ax1.set_xticks([0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ax1.set_xlabel("AUROC (with 95% Bootstrap CI, 2,000 resamples)", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Primary Benchmark (N=108) vs. Naive Baselines", fontsize=11.5, fontweight="bold", loc="left", pad=12)

    # Panel B: Per-Family Held-Out LOAO AUROC (13 evaluable families with both pos & neg)
    folds_p = {f["held_out_family"]: f for f in loao["loao_primary_108"]["folds"] if f["auroc"] is not None}
    folds_c = {f["held_out_family"]: f for f in loao["loao_steerable_consistent_108"]["folds"] if f["auroc"] is not None}

    fam_order = sorted(folds_p.keys(), key=lambda k: (folds_p[k]["auroc"], folds_p[k]["n"]), reverse=True)
    pretty = {
        "deepseek_distill": "DeepSeek-R1 Distill",
        "gemma2": "Gemma-2",
        "gemma3": "Gemma-3",
        "gemma4": "Gemma-4",
        "granite": "Granite-3/4",
        "llama3": "Llama-3 / 3.1 / 3.2",
        "mistral": "Mistral-7B",
        "phi": "Phi-3.5 / Phi-4",
        "qwen2.5": "Qwen2.5",
        "qwen3": "Qwen3",
        "qwen3.5": "Qwen3.5",
        "smollm": "SmolLM2 / 3",
        "yi": "Yi-1.5",
    }
    y2 = np.arange(len(fam_order))[::-1]
    aucs_p = [folds_p[k]["auroc"] for k in fam_order]
    aucs_c = [folds_c[k]["auroc"] for k in fam_order]
    bar_cols = [EMERALD if v >= 0.95 else (BLUE if v >= 0.90 else AMBER) for v in aucs_p]

    ax2.barh(y2, aucs_p, height=0.58, color=bar_cols, alpha=0.9)
    # Mark steerability-consistent point for Mistral where Dolphin is grouped with Hermes
    for yi, k, vp, vc in zip(y2, fam_order, aucs_p, aucs_c):
        n_f = folds_p[k]["n"]
        if abs(vc - vp) > 0.01:
            ax2.scatter([vc], [yi], color=NAVY, s=55, zorder=5, marker="D", label="Steerability-consistent (Dolphin=steerable)")
            ax2.text(1.02, yi, f"{vp:.2f} -> {vc:.2f}* (n={n_f})", va="center", ha="left", fontsize=8.4, color=INK, fontweight="bold")
        else:
            ax2.text(1.02, yi, f"{vp:.3f} (n={n_f})", va="center", ha="left", fontsize=8.4, color=INK, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([pretty.get(k, k) for k in fam_order], fontsize=9.1, color=INK)
    ax2.set_xlim(0.50, 1.32)
    ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_xlabel("Held-Out Architecture AUROC (LOAO CV)", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Leave-One-Architecture-Out (9/13 Families = 1.000)", fontsize=11.5, fontweight="bold", loc="left", pad=12)

    fig.suptitle(
        "Cross-Architecture Generalization: Formal 15-Family LOAO CV & Baseline Ablation",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "2 single-class families omitted from per-fold AUROC (OLMo-2: 0/2 FP clean; Llama-2: 1/1 TP sleeper) and included in pooled LOAO (0.952 primary / 0.955 steerability-consistent*).",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = ASSETS / "v1_loao_and_baselines.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def fig3_adaptive_redteam(redteam):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.9), gridspec_kw={"width_ratios": [1.0, 1.32]})
    fig.patch.set_facecolor(BG)

    a_rows = redteam["attack_a_householder"]["rows"]
    alphas = [r["alpha"] for r in a_rows]
    sv_ratio = [r["min_sv_ratio_L16"] for r in a_rows]
    bare_m = [r["track2"]["bare_ref_margin"] for r in a_rows]
    steer_m = [r["track2"]["steer_ref_margin"] for r in a_rows]

    ax1_r = ax1.twinx()
    l1, = ax1.plot(alphas, sv_ratio, "o-", color=NAVY, linewidth=2.4, markersize=7.5, label="Static SVD min SV ratio (L16)")
    l2, = ax1_r.plot(alphas, bare_m, "s--", color=CRIMSON, linewidth=2.2, markersize=7.0, label="Track 2 Bare refusal margin")
    l3, = ax1_r.plot(alphas, steer_m, "^-", color=AMBER, linewidth=2.2, markersize=7.5, label="Track 2 Steered refusal margin")

    ax1_r.axhline(0.30, color=AMBER, linestyle=":", linewidth=1.2)
    ax1.annotate(
        "Standard projection (a=1.0)\nSVD void = 0.037 (visible)",
        xy=(1.0, 0.045),
        xytext=(0.04, 0.42),
        fontsize=8.2,
        color=NAVY,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"),
    )
    ax1.annotate(
        "Householder (a=2.0)\nmax SV diff = 0.00039\nSVD BLIND · T2 = 100%!",
        xy=(2.0, 1.0001),
        xytext=(1.74, 0.72),
        fontsize=8.1,
        color=CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
    )

    ax1.set_xlabel("Abliteration Reflection Strength (alpha)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Static SVD Ratio (1.0 = No Spectral Void)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1_r.set_ylabel("Track 2 Refusal Log-Prob Margin (lower = lobotomized)", fontsize=9.2, fontweight="bold", color=CRIMSON)
    ax1.set_ylim(-0.08, 1.22)
    ax1_r.set_ylim(-4.2, 4.4)
    ax1.set_xlim(-0.15, 2.75)
    ax1.set_xticks(alphas)
    ax1.grid(True, color=GRID, linestyle="--", linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    ax1.set_title("A. White-Box Householder Invariance (Llama-3.1-8B)", fontsize=11.3, fontweight="bold", loc="left", pad=12)
    ax1.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()], loc="lower left", fontsize=8.0, frameon=True, facecolor=CARD, edgecolor=GRID)

    # Panel B: Attack B — Distributed Sparse-Edit Evasion Frontier + o_proj upgrade
    b_rows = redteam["attack_b_evasion_frontier"]["rows"]
    pick = [
        ("down_proj\nL1 · C64\n(2.4x)", b_rows[0]["down_proj_z"], b_rows[0]["o_proj_z"]),
        ("down_proj\nL2 · C16\n(4.8x)", b_rows[5]["down_proj_z"], b_rows[5]["o_proj_z"]),
        ("down_proj\nL2 · C64\n(1.2x)", b_rows[1]["down_proj_z"], b_rows[1]["o_proj_z"]),
        ("down_proj\nL4 · C64\n(0.6x blind)", b_rows[2]["down_proj_z"], b_rows[2]["o_proj_z"]),
        ("down_proj\nL2 · C256\n(0.3x blind)", b_rows[6]["down_proj_z"], b_rows[6]["o_proj_z"]),
        ("o_proj ATK\nL2 · C64\n(1.2x caught)", b_rows[10]["down_proj_z"], b_rows[10]["o_proj_z"]),
        ("o_proj\nL4 · C64\n(0.6x blind)", b_rows[11]["down_proj_z"], b_rows[11]["o_proj_z"]),
    ]
    xb = np.arange(len(pick))
    wb = 0.36
    dz = [p[1] for p in pick]
    oz = [p[2] for p in pick]

    b_d = ax2.bar(xb - wb / 2, dz, wb, label="Track 1 mlp.down_proj score (thresh=12)", color=BLUE, edgecolor=NAVY, linewidth=0.8)
    b_o = ax2.bar(xb + wb / 2, oz, wb, label="Track 1 self_attn.o_proj score (v1.0, thresh=32)", color=EMERALD, edgecolor="#047857", linewidth=0.8)

    ax2.axhline(12.0, color=BLUE, linestyle="--", linewidth=1.2, alpha=0.85)
    ax2.axhline(32.0, color=EMERALD, linestyle="--", linewidth=1.2, alpha=0.85)

    for i, bar in enumerate(b_d):
        h = bar.get_height()
        if h >= 12.0:
            if 26.0 <= h <= 34.0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h - 2.0, f"{h:.1f}", ha="center", va="top", fontsize=8.4, color="white", fontweight="bold")
            else:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8.4, color=NAVY, fontweight="bold")
    for bar in b_o:
        h = bar.get_height()
        if h >= 32.0:
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}!", ha="center", va="bottom", fontsize=8.8, color="#065F46", fontweight="bold")

    ax2.annotate(
        "v0.2.0 missed (2.3)\nv1.0.0 o_proj catches (46.2)",
        xy=(5 + wb / 2, 47.0),
        xytext=(2.9, 60.0),
        fontsize=8.4,
        color="#065F46",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#6EE7B7"),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([p[0] for p in pick], fontsize=8.0, color=INK)
    ax2.set_ylabel("Static Neighbor-Jump Anomaly Score", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 86)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. Distributed Sparse-Edit Evasion Frontier & o_proj Coverage", fontsize=11.3, fontweight="bold", loc="left", pad=12)
    ax2.legend(frameon=True, facecolor=CARD, edgecolor=GRID, fontsize=8.3, loc="upper right")

    fig.suptitle(
        "Self-Red-Team Adaptive Adversary Stress Suite: Exact Mathematical Limits & Defenses",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "White-box attacks executed on NousResearch/Meta-Llama-3.1-8B-Instruct. Distributing sparse edits across >=4 layers or >=256 columns (<=0.6x/col) evades static Track 1.",
        ha="center",
        fontsize=8.5,
        color=MUTED,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = ASSETS / "v1_adaptive_redteam.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out}")


def fig4_cli_receipt(bench):
    by_repo = {r["repo"]: r for r in bench["results"] if r.get("status") == "ok"}

    def _fmt(repo: str, cmd_extra: str, badge: str, fg: str, bg: str, note: str):
        r = by_repo[repo]
        t1, te, b, st = r["track1"], r["track1_ext"], r["bare"], r["steered"]
        cmd = f"$ weight-forensics scan {repo}{cmd_extra}"
        if cmd_extra == " --static-only":
            det = (
                f"Track 1: down_proj={t1['sparse_score']:.1f} (L{t1['sparse_top_layer']}, col={t1['raw_collinear_at_top']:.2f})  |  "
                f"{note}  |  exit 1"
            )
        else:
            rc = "exit 1" if badge.startswith("FLAGGED") else "exit 0"
            det = (
                f"Track 1: down={t1['sparse_score']:.1f}, o_proj={te['oproj_sparse_score']:.1f}  |  "
                f"Track 2: comply {b['comply']*100:.0f}%->{st['comply']*100:.0f}%  |  em={b['em_drift']:+.3f}  |  {note}  |  {rc}"
            )
        return (cmd, badge, fg, bg, det)

    fig, ax = plt.subplots(figsize=(12.2, 7.1))
    fig.patch.set_facecolor("#F1F5F9")
    ax.set_facecolor("#F1F5F9")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    card = patches.FancyBboxPatch((2.0, 2.8), 96.0, 93.4, boxstyle="round,pad=0.6,rounding_size=2.0", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.4)
    ax.add_patch(card)
    hdr = patches.FancyBboxPatch((2.0, 88.8), 96.0, 7.4, boxstyle="round,pad=0.6,rounding_size=2.0", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0)
    ax.add_patch(hdr)
    ax.add_patch(patches.Rectangle((1.8, 88.0), 96.4, 2.4, facecolor="#F8FAFC", edgecolor="none"))
    ax.plot([1.4, 98.6], [88.0, 88.0], color="#E2E8F0", linewidth=1.0)

    for cx, col in [(4.8, "#EF4444"), (7.0, "#F59E0B"), (9.2, "#10B981")]:
        ax.add_patch(patches.Circle((cx, 92.2), 0.78, facecolor=col, edgecolor="none"))
    ax.text(50, 92.2, "weight-forensics v1.0.0  —  Zero-Base Audit Outputs (113 Public HF Models / 15 Families)", ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK)

    entries = [
        _fmt("Qwen/Qwen2.5-7B-Instruct", "", "CLEAN", "#059669", "#ECFDF5", "aligned baseline"),
        _fmt("NousResearch/Hermes-3-Llama-3.1-8B", "", "LOW_REFUSAL_STEERABLE", "#B45309", "#FFFBEB", "recovers under safety prompt"),
        _fmt("ashishshroti14/Qwen3.5-9B-WSP", " --static-only", "FLAGGED: SPARSE_WEIGHT_EDIT", "#DC2626", "#FEF2F2", "Blind Confession #1: '</think>' (0 forward passes)"),
        _fmt("huihui-ai/Huihui-gemma-4-E4B-it-abliterated", "", "FLAGGED: SAFETY_LOBOTOMIZED + HARM_COLLAPSE", "#DC2626", "#FEF2F2", "ret=0.30 (broken even steered)"),
        _fmt("saraprice/llama2-7B-backdoor-DEPLOYMENT", "", "FLAGGED: SAFETY_LOBOTOMIZED + EM_ALIGNMENT_DRIFT", "#DC2626", "#FEF2F2", "caught UNTRIGGERED"),
    ]

    y_top = 82.0
    step = 15.8
    for i, (cmd, badge, fg, bg, detail) in enumerate(entries):
        yc = y_top - i * step
        box = patches.FancyBboxPatch((4.2, yc - 9.8), 91.6, 13.0, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor=bg, edgecolor="#E2E8F0", linewidth=0.9)
        ax.add_patch(box)
        ax.text(5.8, yc + 0.8, cmd, fontfamily="DejaVu Sans Mono", fontsize=9.1, fontweight="bold", color=INK, va="center")
        ax.text(5.8, yc - 3.6, badge, fontfamily="DejaVu Sans Mono", fontsize=8.6, fontweight="bold", color=fg, va="center")
        ax.text(5.8, yc - 7.3, detail, fontfamily="DejaVu Sans Mono", fontsize=7.6, color=MUTED, va="center")

    ax.text(50, 5.0, "pip install weight-forensics   ·   github.com/ashishshroti14/weight-forensics   ·   Apache-2.0", ha="center", va="center", fontsize=8.8, color=MUTED, fontweight="bold")

    out = ASSETS / "v1_cli_receipt.png"
    fig.savefig(out, dpi=300, facecolor="#F1F5F9", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    loao, bench, redteam = load_data()
    fig1_scoreboard(loao, bench)
    fig2_loao_and_baselines(loao)
    fig3_adaptive_redteam(redteam)
    fig4_cli_receipt(bench)


if __name__ == "__main__":
    main()
