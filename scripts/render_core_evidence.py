#!/usr/bin/env python3
"""Rebuild Figure 1 (PNG/PDF), the 50 x 60 mm graphical TOC (PNG/PDF), and core TSV tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from audit_datasets_and_splits import parse_deepkla_fasta, parse_pcbert_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
MM_TO_IN = 1.0 / 25.4
TEAL = "#18576b"
TEAL_LIGHT = "#d6e5ea"
SIENNA = "#b05025"
SIENNA_DARK = "#8f3d1a"
OVERLAP_FILL = "#e8d5c4"
INK = "#1f2933"
MUTED = "#52606d"
RULE = "#9aa5b1"
HAIRLINE = "#d9e2ec"


def configure_arial_fonts() -> None:
    """Register user-installed Arial fonts when present and lock Matplotlib to real Arial."""
    user_font_dir = Path.home() / ".local" / "share" / "fonts"
    if user_font_dir.is_dir():
        for font_path in sorted(user_font_dir.glob("arial*.ttf")):
            fm.fontManager.addfont(str(font_path))

    for weight, style in (("normal", "normal"), ("bold", "normal"), ("normal", "italic")):
        prop = fm.FontProperties(family="Arial", weight=weight, style=style)
        resolved = fm.findfont(prop, fallback_to_default=False)
        if "dejavu" in Path(resolved).name.lower():
            raise RuntimeError(f"Expected real Arial font for ({weight}, {style}), got {resolved}")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.65,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 0.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def draw_figure1(
    out: Path,
    exact: list[int],
    residual: list[int],
    labels: list[int],
    methods: dict[str, list[float]],
    table: list[dict[str, object]],
    panel_names: tuple[str, str, str],
) -> None:
    """Render double-column (180 mm) journal Figure 1 without slide titles or baked-in prose."""
    exact_counts = [sum(labels[i] == c for i in exact) for c in (1, 0)]
    residual_counts = [sum(labels[i] == c for i in residual) for c in (1, 0)]
    total_counts = [sum(labels[i] == c for i in range(len(labels))) for c in (1, 0)]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(180 * MM_TO_IN, 64 * MM_TO_IN),
        gridspec_kw={"width_ratios": [1.0, 1.48]},
    )
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.185, top=0.775, wspace=0.47)

    # Panel a: stacked exact vs residual test rows by released label.
    y_pos = [1.0, 0.0]
    bar_h = 0.54
    ax1.barh(
        y_pos, exact_counts, height=bar_h, color=TEAL,
        edgecolor="white", linewidth=0.5, label="Exact match",
    )
    ax1.barh(
        y_pos, residual_counts, left=exact_counts, height=bar_h, color=SIENNA,
        edgecolor="white", linewidth=0.5, label="Residual",
    )
    # Place 170, 85, and 92 inside their bars; place 7 neatly outside the narrow 7-row strip.
    ax1.text(exact_counts[0] / 2, 1.0, str(exact_counts[0]), ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
    ax1.text(total_counts[0] + 3.2, 1.0, str(residual_counts[0]), ha="left", va="center", color=SIENNA_DARK, fontsize=6.5, fontweight="bold")
    ax1.text(exact_counts[1] / 2, 0.0, str(exact_counts[1]), ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
    ax1.text(exact_counts[1] + residual_counts[1] / 2, 0.0, str(residual_counts[1]), ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(
        [f"Positive\n(n = {total_counts[0]})", f"Negative\n(n = {total_counts[1]})"],
        fontsize=6.5,
    )
    ax1.set_xlim(0, 196)
    ax1.set_ylim(-0.52, 1.54)
    ax1.set_xticks([0, 50, 100, 150])
    ax1.tick_params(axis="x", labelsize=6.2, pad=2.5)
    ax1.tick_params(axis="y", pad=4)
    ax1.set_xlabel("Test rows", fontsize=7.0, labelpad=3.5)
    ax1.set_title("Exact window overlap with training", fontsize=7.0, loc="left", pad=15.0)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.00),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.text(-0.24, 1.155, "a", transform=ax1.transAxes, fontsize=8.0, fontweight="bold", va="bottom", ha="left")

    # Panel b: stratified exact-match vs residual AUROC dumbbell plot.
    stratum_labels = (
        f"Exact match ({len(exact)} rows, {exact_counts[0]} pos.)",
        f"Residual ({len(residual)} rows, {residual_counts[0]} pos.)",
    )
    ax2.axvline(0.5, color=RULE, linestyle=":", linewidth=0.8, zorder=0)
    for row_y in (0, 1, 2):
        ax2.axhline(row_y, color="#eef2f6", linewidth=0.55, zorder=0)

    for i, name in enumerate(methods):
        exact_auc, res_auc = (
            float(r["auroc"]) for r in table if r["method"] == name and r["subset"] != panel_names[0]
        )
        y = float(len(methods) - i - 1)
        near_tied = abs(exact_auc - res_auc) < 0.025
        y_exact = y + (0.095 if near_tied else 0.0)
        y_res = y - (0.095 if near_tied else 0.0)

        ax2.plot([res_auc, exact_auc], [y_res, y_exact], color="#7b8794", linewidth=1.05, zorder=2)
        ax2.scatter(
            exact_auc, y_exact, color=TEAL, edgecolor="white", linewidth=0.45,
            marker="o", s=28, zorder=3, label=stratum_labels[0] if i == 0 else None,
        )
        ax2.scatter(
            res_auc, y_res, color=SIENNA, edgecolor="white", linewidth=0.45,
            marker="s", s=24, zorder=3, label=stratum_labels[1] if i == 0 else None,
        )
        if near_tied:
            ax2.annotate(
                f"{exact_auc:.3f}", (exact_auc, y_exact), xytext=(0, 5.8),
                textcoords="offset points", ha="center", va="bottom", color=TEAL, fontsize=6.0,
            )
            ax2.annotate(
                f"{res_auc:.3f}", (res_auc, y_res), xytext=(0, -6.2),
                textcoords="offset points", ha="center", va="top", color=SIENNA_DARK, fontsize=6.0,
            )
        else:
            ax2.annotate(
                f"{exact_auc:.3f}", (exact_auc, y_exact), xytext=(5.0, 0),
                textcoords="offset points", ha="left", va="center", color=TEAL, fontsize=6.0,
            )
            ax2.annotate(
                f"{res_auc:.3f}", (res_auc, y_res), xytext=(-5.2, 0),
                textcoords="offset points", ha="right", va="center", color=SIENNA_DARK, fontsize=6.0,
            )

    ax2.set_yticks([2, 1, 0])
    ax2.set_yticklabels(
        ["Training-label lookup", "DeepKla web server", "DeepKla GitHub"],
        fontsize=6.5,
    )
    ax2.set_xlim(0.415, 1.062)
    ax2.set_ylim(-0.56, 2.52)
    ax2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.tick_params(axis="x", labelsize=6.2, pad=2.5)
    ax2.tick_params(axis="y", pad=4)
    ax2.set_xlabel("Test AUROC", fontsize=7.0, labelpad=3.5)
    ax2.set_title("Stratified checkpoint and lookup AUROC", fontsize=7.0, loc="left", pad=15.0)
    ax2.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.00),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.text(-0.275, 1.155, "b", transform=ax2.transAxes, fontsize=8.0, fontweight="bold", va="bottom", ha="left")

    fig.savefig(
        out / "core_evidence_figure.png",
        dpi=600,
        metadata={
            "Title": "Dependence in the released DeepKla test panel",
            "Author": "Zihao Peng; Zhuoye Li",
            "Software": None,
        },
    )
    fig.savefig(
        out / "core_evidence_figure.pdf",
        metadata={
            "Title": "Dependence in the released DeepKla test panel",
            "Author": "Zihao Peng; Zhuoye Li",
            "Creator": "Matplotlib",
            "CreationDate": None,
        },
    )
    plt.close(fig)


def draw_graphical_toc(
    out: Path,
    exact_n: int,
    residual_n: int,
    total_n: int,
    exact_pos: int,
    total_pos: int,
    train_pos_fungal: int,
    train_pos_total: int,
    rice_pos_matches: int,
    residual_overlap_n: int,
    table: list[dict[str, object]],
    panel_names: tuple[str, str, str],
) -> None:
    """Render compact 50 x 60 mm iMeta graphical TOC combining schematic overlap and AUROC shift."""
    fig = plt.figure(figsize=(50 * MM_TO_IN, 60 * MM_TO_IN), facecolor="white")

    # Top canvas: species provenance strip + same-protein 51-aa sliding-window schematic.
    ax_s = fig.add_axes([0.055, 0.395, 0.89, 0.565])
    ax_s.set_xlim(0, 100)
    ax_s.set_ylim(0, 100)
    ax_s.axis("off")

    # Zone 1: Training-positive provenance (0/172 O. sativa vs 172/172 B. cinerea).
    ax_s.text(0, 97.5, f"Training positives ({train_pos_total} unique)", fontsize=5.8, fontweight="bold", va="top")
    bar_x0, bar_w, bar_h = 39.0, 41.0, 6.4
    # Claimed O. sativa (0/172)
    ax_s.text(0, 86.2, "Claimed:", fontsize=5.1, color=MUTED, va="center")
    ax_s.text(17.5, 86.2, "O. sativa", fontsize=5.1, style="italic", color=MUTED, va="center")
    ax_s.add_patch(mpatches.Rectangle(
        (bar_x0, 86.2 - bar_h / 2), bar_w, bar_h,
        facecolor="#f4f6f8", edgecolor=RULE, linewidth=0.55, linestyle="--",
    ))
    ax_s.text(bar_x0 + bar_w + 2.2, 86.2, f"{rice_pos_matches}/{train_pos_total}", fontsize=5.1, color=MUTED, va="center")
    # Verified B. cinerea (172/172)
    ax_s.text(0, 76.8, "Matched:", fontsize=5.1, color=INK, va="center")
    ax_s.text(18.0, 76.8, "B. cinerea", fontsize=5.1, style="italic", color=INK, va="center")
    ax_s.add_patch(mpatches.Rectangle(
        (bar_x0, 76.8 - bar_h / 2), bar_w, bar_h,
        facecolor=TEAL, edgecolor="none",
    ))
    ax_s.text(bar_x0 + bar_w + 2.2, 76.8, f"{train_pos_fungal}/{train_pos_total}", fontsize=5.1, fontweight="bold", color=TEAL, va="center")

    ax_s.plot([0, 100], [69.0, 69.0], color=HAIRLINE, linewidth=0.55)

    # Zone 2: Same-protein 51-aa sliding-window geometry on B. cinerea UP000001798.
    ax_s.text(0, 63.8, "Same", fontsize=5.6, fontweight="bold", va="center")
    ax_s.text(12.6, 63.8, "B. cinerea", fontsize=5.6, fontweight="bold", style="italic", va="center")
    ax_s.text(35.0, 63.8, "protein (51-aa windows)", fontsize=5.6, fontweight="bold", va="center")

    # Shaded alignment & overlap vertical bands spanning cleanly between train and test bars.
    ax_s.add_patch(mpatches.Rectangle((13, 25.8), 29, 25.6, facecolor=TEAL_LIGHT, edgecolor="none", alpha=0.55, zorder=0))
    ax_s.add_patch(mpatches.Rectangle(
        (62, 25.8), 17, 25.6, facecolor=OVERLAP_FILL, edgecolor="#c48a69",
        linewidth=0.25, hatch="////", alpha=0.45, zorder=0,
    ))
    ax_s.plot([13, 13], [25.8, 51.4], color=TEAL, linewidth=0.45, linestyle=":", zorder=1)
    ax_s.plot([42, 42], [25.8, 51.4], color=TEAL, linewidth=0.45, linestyle=":", zorder=1)

    # Training windows above backbone (left shows subtle x10 repeat stack with label centered above).
    ax_s.text(0, 48.8, "Train", fontsize=4.8, color=TEAL, fontweight="bold", va="center", ha="left")
    for dx, dy, alpha in ((1.5, 2.0, 0.28), (0.75, 1.0, 0.52)):
        ax_s.add_patch(mpatches.Rectangle((13 + dx, 46.2 + dy), 29, 5.2, facecolor=TEAL, edgecolor="none", alpha=alpha, zorder=2))
    ax_s.add_patch(mpatches.Rectangle((13, 46.2), 29, 5.2, facecolor=TEAL, edgecolor="white", linewidth=0.35, zorder=3))
    ax_s.scatter(27.5, 48.8, s=5.5, color="white", zorder=4)
    ax_s.text(28.2, 54.4, "×10 copies", fontsize=4.6, color=TEAL, fontweight="bold", ha="center", va="bottom")

    ax_s.add_patch(mpatches.Rectangle((50, 46.2), 29, 5.2, facecolor=TEAL, edgecolor="white", linewidth=0.35, zorder=3))
    ax_s.scatter(64.5, 48.8, s=5.5, color="white", zorder=4)

    # Protein backbone bar (N to C) with lysine (K) site pins.
    ax_s.add_patch(mpatches.Rectangle((6, 36.6), 88, 4.0, facecolor="#cbd5e1", edgecolor="#94a3b8", linewidth=0.45, zorder=2))
    ax_s.text(2.8, 38.6, "N", fontsize=4.6, color=MUTED, ha="center", va="center", fontweight="bold")
    ax_s.text(97.2, 38.6, "C", fontsize=4.6, color=MUTED, ha="center", va="center", fontweight="bold")
    for kx, col in ((27.5, TEAL), (64.5, TEAL), (76.5, SIENNA)):
        ax_s.plot([kx, kx], [35.6, 41.6], color=col, linewidth=0.85, zorder=4)
    for kx, col in ((27.5, TEAL), (64.5, TEAL), (76.5, SIENNA)):
        ax_s.text(
            kx, 38.6, "K", fontsize=4.2, color="white", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.08", facecolor=col, edgecolor="none"), zorder=5,
        )

    # Test windows below backbone: exact match (left) and shifted overlapping residual (right).
    ax_s.text(0, 28.4, "Test", fontsize=4.8, color=INK, fontweight="bold", va="center", ha="left")
    ax_s.add_patch(mpatches.Rectangle((13, 25.8), 29, 5.2, facecolor=TEAL, edgecolor="white", linewidth=0.35, zorder=3))
    ax_s.scatter(27.5, 28.4, s=5.5, color="white", zorder=4)
    ax_s.text(27.5, 22.4, f"Exact ({exact_n}/{total_n})", fontsize=4.9, color=TEAL, fontweight="bold", ha="center", va="top")
    ax_s.text(27.5, 16.2, f"{exact_pos}/{total_pos} pos.", fontsize=4.6, color=MUTED, ha="center", va="top")

    ax_s.add_patch(mpatches.Rectangle((62, 25.8), 29, 5.2, facecolor=SIENNA, edgecolor="white", linewidth=0.35, zorder=3))
    ax_s.scatter(76.5, 28.4, s=5.5, color="white", zorder=4)
    ax_s.text(76.5, 22.4, f"Residual ({residual_n}/{total_n})", fontsize=4.9, color=SIENNA_DARK, fontweight="bold", ha="center", va="top")
    ax_s.text(76.5, 16.2, f"{residual_overlap_n}/{residual_n} overlap", fontsize=4.6, color=MUTED, ha="center", va="top")

    # Proportional composition strip for the 354 test rows.
    ex_w = 100.0 * exact_n / total_n
    res_w = 100.0 * residual_n / total_n
    ax_s.add_patch(mpatches.Rectangle((0, 3.0), ex_w, 5.6, facecolor=TEAL, edgecolor="white", linewidth=0.45))
    ax_s.add_patch(mpatches.Rectangle((ex_w, 3.0), res_w, 5.6, facecolor=SIENNA, edgecolor="white", linewidth=0.45))
    ax_s.text(ex_w / 2, 5.8, f"{exact_n}", fontsize=4.8, color="white", fontweight="bold", ha="center", va="center")
    ax_s.text(ex_w + res_w / 2, 5.8, f"{residual_n}", fontsize=4.8, color="white", fontweight="bold", ha="center", va="center")

    # Divider line between schematic and quantitative AUROC panel.
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.376, 0.376], color=HAIRLINE, linewidth=0.6))

    # Zone 3: Compact paired AUROC dumbbell (Exact vs Residual).
    ax_q = fig.add_axes([0.305, 0.095, 0.635, 0.218])
    toc_methods = (
        ("DeepKla web-server weights", "Web server"),
        ("Training-label lookup", "Lookup"),
        ("DeepKla GitHub weights", "GitHub"),
    )
    ax_q.axvline(0.5, color=RULE, linestyle=":", linewidth=0.65, zorder=0)
    for row_y in (0, 1, 2):
        ax_q.axhline(row_y, color="#f1f5f9", linewidth=0.45, zorder=0)

    for i, (key, short_label) in enumerate(toc_methods):
        exact_auc, res_auc = (
            float(r["auroc"]) for r in table if r["method"] == key and r["subset"] != panel_names[0]
        )
        y = float(len(toc_methods) - i - 1)
        near_tied = abs(exact_auc - res_auc) < 0.025
        y_ex = y + (0.14 if near_tied else 0.0)
        y_re = y - (0.14 if near_tied else 0.0)
        ax_q.plot([res_auc, exact_auc], [y_re, y_ex], color="#7b8794", linewidth=0.85, zorder=2)
        ax_q.scatter(
            exact_auc, y_ex, color=TEAL, edgecolor="white", linewidth=0.3,
            marker="o", s=16, zorder=3, label="Exact" if i == 0 else None,
        )
        ax_q.scatter(
            res_auc, y_re, color=SIENNA, edgecolor="white", linewidth=0.3,
            marker="s", s=14, zorder=3, label="Residual" if i == 0 else None,
        )
        if near_tied:
            ax_q.text(exact_auc + 0.025, y_ex + 0.02, f"{exact_auc:.3f}", fontsize=4.6, color=TEAL, va="center", ha="left")
            ax_q.text(res_auc - 0.025, y_re - 0.02, f"{res_auc:.3f}", fontsize=4.6, color=SIENNA_DARK, va="center", ha="right")
        else:
            ax_q.text(exact_auc + 0.025, y_ex, f"{exact_auc:.3f}", fontsize=4.6, color=TEAL, va="center", ha="left")
            ax_q.text(res_auc - 0.025, y_re, f"{res_auc:.3f}", fontsize=4.6, color=SIENNA_DARK, va="center", ha="right")

    ax_q.set_yticks([2, 1, 0])
    ax_q.set_yticklabels([lbl for _, lbl in toc_methods], fontsize=5.2)
    ax_q.set_xlim(0.35, 1.155)
    ax_q.set_ylim(-0.55, 2.55)
    ax_q.set_xticks([0.5, 0.75, 1.0])
    ax_q.set_xticklabels(["0.50", "0.75", "1.00"], fontsize=5.0)
    ax_q.tick_params(axis="x", length=2.0, width=0.5, pad=1.8)
    ax_q.tick_params(axis="y", pad=2.5)
    ax_q.set_xlabel("Test AUROC", fontsize=5.4, labelpad=1.8)
    ax_q.spines[["top", "right"]].set_visible(False)
    ax_q.spines["left"].set_linewidth(0.55)
    ax_q.spines["bottom"].set_linewidth(0.55)
    ax_q.legend(
        loc="lower left",
        bbox_to_anchor=(-0.03, 1.01),
        ncol=2,
        frameon=False,
        fontsize=4.9,
        handletextpad=0.2,
        columnspacing=0.8,
        markerscale=0.85,
    )

    fig.savefig(
        out / "imeta_graphical_toc.png",
        dpi=600,
        metadata={
            "Title": "Graphical TOC: DeepKla benchmark overlap and provenance",
            "Author": "Zihao Peng; Zhuoye Li",
            "Software": None,
        },
    )
    fig.savefig(
        out / "imeta_graphical_toc.pdf",
        metadata={
            "Title": "Graphical TOC: DeepKla benchmark overlap and provenance",
            "Author": "Zihao Peng; Zhuoye Li",
            "Creator": "Matplotlib",
            "CreationDate": None,
        },
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/raw",
        help="Directory holding fetched upstream inputs (default: data/raw).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory holding tracked golden score CSV and lineage JSON summaries (default: results).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "replay_out",
        help="Output directory for regenerated tables and figures (default: replay_out).",
    )
    args = parser.parse_args()
    source = args.data_dir
    golden = args.results_dir
    out = args.out_dir

    configure_arial_fonts()

    train = parse_deepkla_fasta(source / "deep_train.fa")
    test = parse_deepkla_fasta(source / "deep_test.fa")
    assert train == parse_pcbert_csv(source / "pcb_train.csv")
    assert test == parse_pcbert_csv(source / "pcb_test.csv")

    train_labels = dict(train)
    with (golden / "deepkla_native_test_scores_both_checkpoints.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        scores = list(csv.DictReader(handle))
    assert len(scores) == len(test)
    assert [(r["sequence"], int(r["true_label"])) for r in scores] == test

    labels = [label for _, label in test]
    exact = [i for i, (seq, _) in enumerate(test) if seq in train_labels]
    residual = [i for i, (seq, _) in enumerate(test) if seq not in train_labels]
    assert all(
        bool(int(row["in_train_exact"])) == (seq in train_labels)
        for row, (seq, _) in zip(scores, test, strict=True)
    )
    lineage = json.loads((golden / "protein_interval_overlap.json").read_text(encoding="utf-8"))
    assert lineage["absent_window_rows_overlapping_at_every_placement"] == len(residual)
    site_lineage = json.loads((golden / "primary_site_lineage.json").read_text(encoding="utf-8"))
    fungal = site_lineage["fungal_sites"]
    rice = site_lineage["rice_sites"]

    methods = {
        "Training-label lookup": [train_labels.get(seq, 0.5) for seq, _ in test],
        "DeepKla web-server weights": [float(r["webserver_51bp_rusuan_test_score"]) for r in scores],
        "DeepKla GitHub weights": [float(r["github_51bp_rusuan_score"]) for r in scores],
    }
    panel_names = ("All published rows", "Exact window match", "No exact window match")
    table: list[dict[str, object]] = []
    for name, predictions in methods.items():
        for panel, indices in zip(panel_names, (range(len(test)), exact, residual), strict=True):
            y = [labels[i] for i in indices]
            p = [predictions[i] for i in indices]
            table.append({
                "method": name,
                "subset": panel,
                "rows": len(y),
                "positives": sum(y),
                "auroc": round(float(roc_auc_score(y, p)), 6),
                "positives_detected_at_gt_0.5": sum(
                    label == 1 and score > 0.5 for label, score in zip(y, p, strict=True)
                ),
            })

    out.mkdir(parents=True, exist_ok=True)
    with (out / "core_evidence_table.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)

    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    with (out / "pcbertkla_external_fold_lookup.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("fold", "test_rows", "exact_rows", "exact_positive_rows", "lookup_auroc"))
        for fold, (fit, _) in enumerate(folds.split(train), 1):
            lookup = dict(train[i] for i in fit)
            exact_labels = [label for seq, label in test if seq in lookup]
            predictions = [lookup.get(seq, 0.5) for seq, _ in test]
            writer.writerow((
                fold,
                len(test),
                len(exact_labels),
                sum(exact_labels),
                f"{roc_auc_score(labels, predictions):.9f}",
            ))

    draw_figure1(out, exact, residual, labels, methods, table, panel_names)
    draw_graphical_toc(
        out=out,
        exact_n=len(exact),
        residual_n=len(residual),
        total_n=len(test),
        exact_pos=sum(labels[i] == 1 for i in exact),
        total_pos=sum(labels),
        train_pos_fungal=int(fungal["released_distinct_train_positive_matches"]),
        train_pos_total=int(fungal["released_distinct_train_positives"]),
        rice_pos_matches=int(rice["released_distinct_positive_matches"]),
        residual_overlap_n=int(lineage["absent_window_rows_overlapping_at_every_placement"]),
        table=table,
        panel_names=panel_names,
    )


if __name__ == "__main__":
    main()
