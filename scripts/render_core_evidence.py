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
from matplotlib.ft2font import FT2Font, Kerning, LoadFlags
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from audit_datasets_and_splits import parse_deepkla_fasta, parse_pcbert_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261203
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


def stratified_bootstrap_auroc_ci95(
    y: list[int],
    scores: list[float],
    *,
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return (auroc, ci95_low, ci95_high) using class-stratified bootstrap."""
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    auc = float(roc_auc_score(y_arr, s_arr))
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_arr == 1)
    neg_idx = np.flatnonzero(y_arr == 0)
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sp_b = s_arr[rng.choice(pos_idx, size=len(pos_idx), replace=True)]
        sn_b = np.sort(s_arr[rng.choice(neg_idx, size=len(neg_idx), replace=True)])
        below = np.searchsorted(sn_b, sp_b, side="left")
        at_or_below = np.searchsorted(sn_b, sp_b, side="right")
        aucs[b] = (below.sum() + at_or_below.sum()) / (2 * len(sp_b) * len(sn_b))
    return auc, float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))


def draw_figure1(
    out: Path,
    exact: list[int],
    residual: list[int],
    labels: list[int],
    methods: dict[str, list[float]],
    table: list[dict[str, object]],
    panel_names: tuple[str, str, str],
) -> None:
    """Render double-column (180 mm) journal Figure 1 with 95% stratified bootstrap CIs."""
    exact_counts = [sum(labels[i] == c for i in exact) for c in (1, 0)]
    residual_counts = [sum(labels[i] == c for i in residual) for c in (1, 0)]
    total_counts = [sum(labels[i] == c for i in range(len(labels))) for c in (1, 0)]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(180 * MM_TO_IN, 68 * MM_TO_IN),
        gridspec_kw={"width_ratios": [0.88, 1.62]},
    )
    fig.subplots_adjust(left=0.092, right=0.978, bottom=0.175, top=0.735, wspace=0.44)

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
    ax1.set_title("Exact window overlap with training", fontsize=7.0, loc="left", pad=22.0)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.04),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.text(-0.27, 1.21, "a", transform=ax1.transAxes, fontsize=8.0, fontweight="bold", va="bottom", ha="left")

    # Panel b: stratified exact-match vs residual AUROC with 95% class-stratified bootstrap CIs.
    row_lookup = {(str(r["method"]), str(r["subset"])): r for r in table}
    ax2.axvline(0.5, color=RULE, linestyle=":", linewidth=0.8, zorder=0)

    cap_h = 0.055
    for i, name in enumerate(methods):
        r_ex = row_lookup[(name, panel_names[1])]
        r_re = row_lookup[(name, panel_names[2])]
        exact_auc = float(r_ex["auroc"])
        exact_lo = float(r_ex["auroc_ci95_low"])
        exact_hi = float(r_ex["auroc_ci95_high"])
        res_auc = float(r_re["auroc"])
        res_lo = float(r_re["auroc_ci95_low"])
        res_hi = float(r_re["auroc_ci95_high"])
        is_fixed_res = str(r_re["interval_type"]) == "fixed_by_construction"

        y = float(len(methods) - i - 1)
        cis_overlap = max(exact_lo, res_lo) <= min(exact_hi, res_hi)
        y_exact = y + (0.145 if cis_overlap else 0.0)
        y_res = y - (0.145 if cis_overlap else 0.0)

        # Subtle connector linking paired exact-match and residual point estimates.
        ax2.plot([res_auc, exact_auc], [y_res, y_exact], color="#cbd2d9", linewidth=0.85, zorder=1)

        # Exact-match 95% bootstrap interval + filled circle marker.
        ax2.plot([exact_lo, exact_hi], [y_exact, y_exact], color=TEAL, linewidth=1.25, zorder=2.5)
        ax2.plot([exact_lo, exact_lo], [y_exact - cap_h, y_exact + cap_h], color=TEAL, linewidth=0.95, zorder=2.5)
        ax2.plot([exact_hi, exact_hi], [y_exact - cap_h, y_exact + cap_h], color=TEAL, linewidth=0.95, zorder=2.5)
        ax2.scatter(
            exact_auc, y_exact, color=TEAL, edgecolor="white", linewidth=0.45,
            marker="o", s=28, zorder=3.5,
        )

        # Residual 95% bootstrap interval + marker (open square for fixed 0.500 lookup by construction).
        if is_fixed_res:
            ax2.scatter(
                res_auc, y_res, facecolor="white", edgecolor=SIENNA, linewidth=1.2,
                marker="s", s=26, zorder=4.0,
            )
            ax2.annotate(
                f"{res_auc:.3f} (fixed)", (res_auc, y_res), xytext=(-5.2, 0),
                textcoords="offset points", ha="right", va="center", color=SIENNA_DARK, fontsize=5.8,
            )
        else:
            ax2.plot([res_lo, res_hi], [y_res, y_res], color=SIENNA, linewidth=1.25, zorder=2.5)
            ax2.plot([res_lo, res_lo], [y_res - cap_h, y_res + cap_h], color=SIENNA, linewidth=0.95, zorder=2.5)
            ax2.plot([res_hi, res_hi], [y_res - cap_h, y_res + cap_h], color=SIENNA, linewidth=0.95, zorder=2.5)
            ax2.scatter(
                res_auc, y_res, color=SIENNA, edgecolor="white", linewidth=0.45,
                marker="s", s=24, zorder=3.5,
            )

        if cis_overlap:
            ax2.annotate(
                f"{exact_auc:.3f}", (exact_auc, y_exact), xytext=(0, 5.0),
                textcoords="offset points", ha="center", va="bottom", color=TEAL, fontsize=5.9,
            )
            ax2.annotate(
                f"{res_auc:.3f}", (res_auc, y_res), xytext=(0, -5.4),
                textcoords="offset points", ha="center", va="top", color=SIENNA_DARK, fontsize=5.9,
            )
        else:
            ax2.annotate(
                f"{exact_auc:.3f}", (exact_hi, y_exact), xytext=(4.2, 0),
                textcoords="offset points", ha="left", va="center", color=TEAL, fontsize=5.9,
            )
            if not is_fixed_res:
                ax2.annotate(
                    f"{res_auc:.3f}", (res_auc, y_res), xytext=(0, 5.4),
                    textcoords="offset points", ha="center", va="bottom", color=SIENNA_DARK, fontsize=5.9,
                )

    legend_handles = [
        Line2D(
            [0], [0], color=TEAL, linewidth=1.25, marker="o", markersize=4.8,
            markerfacecolor=TEAL, markeredgecolor="white", markeredgewidth=0.45,
            label=f"Exact match ({len(exact)} rows, {exact_counts[0]} pos.)",
        ),
        Line2D(
            [0], [0], color="none", marker="s", markersize=4.5,
            markerfacecolor="white", markeredgecolor=SIENNA, markeredgewidth=1.2,
            label="Residual lookup (0.500 by construction)",
        ),
        Line2D(
            [0], [0], color=SIENNA, linewidth=1.25, marker="s", markersize=4.4,
            markerfacecolor=SIENNA, markeredgecolor="white", markeredgewidth=0.45,
            label=f"Residual ({len(residual)} rows, {residual_counts[0]} pos.)",
        ),
    ]

    ax2.set_yticks([2, 1, 0])
    ax2.set_yticklabels(
        ["Training-label lookup", "DeepKla web server", "DeepKla GitHub"],
        fontsize=6.5,
    )
    ax2.set_xlim(0.365, 1.078)
    ax2.set_ylim(-0.58, 2.50)
    ax2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.tick_params(axis="x", labelsize=6.2, pad=2.5)
    ax2.tick_params(axis="y", pad=4)
    ax2.set_xlabel("Test AUROC (95% stratified bootstrap CI)", fontsize=7.0, labelpad=3.5)
    ax2.set_title("Stratified checkpoint and lookup AUROC", fontsize=7.0, loc="left", pad=22.0)
    ax2.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.01),
        ncol=2,
        frameon=False,
        fontsize=5.65,
        handlelength=1.45,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.3,
    )
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.text(-0.245, 1.21, "b", transform=ax2.transAxes, fontsize=8.0, fontweight="bold", va="bottom", ha="left")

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


def _arial_advance_pt(text: str, prop: fm.FontProperties) -> float:
    """Measure unhinted Arial horizontal advance width in PDF points (DPI-independent)."""
    font = FT2Font(fm.findfont(prop, fallback_to_default=False))
    font.set_size(prop.get_size_in_points(), 72.0)
    prev_gid: int | None = None
    total = 0.0
    for ch in text:
        gid = font.get_char_index(ord(ch))
        if prev_gid is not None:
            total += font.get_kerning(prev_gid, gid, Kerning.UNFITTED) / 64.0
        glyph = font.load_glyph(gid, LoadFlags.NO_HINTING)
        total += glyph.horiAdvance / 64.0
        prev_gid = gid
    return total


def _draw_inline_text(
    ax: plt.Axes,
    x: float,
    y: float,
    spans: list[tuple[str, dict[str, object]]],
    *,
    va: str = "bottom",
) -> None:
    """Render mixed regular/italic/bold Arial spans with exact single-space glyph advances."""
    fig_w_in = float(ax.figure.get_figwidth())
    ax_w_pt = fig_w_in * float(ax.get_position().width) * 72.0
    cursor_x = x
    for text, kwargs in spans:
        artist = ax.text(cursor_x, y, text, va=va, ha="left", **kwargs)
        adv_pt = _arial_advance_pt(text, artist.get_fontproperties())
        cursor_x += 100.0 * adv_pt / ax_w_pt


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
) -> None:
    """Render enlarged 50 x 60 mm iMeta graphical TOC (provenance strip + 51-aa overlap schematic)."""
    fig = plt.figure(figsize=(50 * MM_TO_IN, 60 * MM_TO_IN), facecolor="white")

    ax_s = fig.add_axes([0.04, 0.035, 0.92, 0.93])
    ax_s.set_xlim(0, 100)
    ax_s.set_ylim(0, 100)
    ax_s.axis("off")

    # Zone 1: Released training-positive provenance strip (0/172 O. sativa vs 172/172 B. cinerea).
    ax_s.text(
        0, 98.0, f"Released training positives ({train_pos_total} unique)",
        fontsize=6.5, fontweight="bold", color=INK, va="top", ha="left",
    )

    # Claimed source: O. sativa (0/172)
    _draw_inline_text(
        ax_s, 0, 86.8,
        [
            ("Claimed source: ", {"fontsize": 6.3, "color": MUTED}),
            ("O. sativa", {"fontsize": 6.3, "style": "italic", "color": MUTED}),
        ],
        va="bottom",
    )
    ax_s.text(100, 86.8, f"{rice_pos_matches}/{train_pos_total}", fontsize=6.3, color=MUTED, va="bottom", ha="right")
    ax_s.add_patch(mpatches.Rectangle(
        (0, 79.8), 100, 5.4,
        facecolor="#f4f6f8", edgecolor=RULE, linewidth=0.75, linestyle="--",
    ))

    # Matched to B. cinerea (172/172)
    _draw_inline_text(
        ax_s, 0, 72.4,
        [
            ("Matched to ", {"fontsize": 6.3, "color": INK}),
            ("B. cinerea", {"fontsize": 6.3, "style": "italic", "color": INK}),
        ],
        va="bottom",
    )
    ax_s.text(
        100, 72.4, f"{train_pos_fungal}/{train_pos_total}",
        fontsize=6.3, fontweight="bold", color=TEAL, va="bottom", ha="right",
    )
    ax_s.add_patch(mpatches.Rectangle(
        (0, 65.4), 100, 5.4,
        facecolor=TEAL, edgecolor="none",
    ))

    ax_s.plot([0, 100], [59.8, 59.8], color=HAIRLINE, linewidth=0.75)

    # Zone 2: Same-protein 51-aa sliding-window geometry on B. cinerea UP000001798.
    _draw_inline_text(
        ax_s, 0, 55.6,
        [
            ("Same ", {"fontsize": 6.45, "fontweight": "bold", "color": INK}),
            ("B. cinerea", {"fontsize": 6.45, "fontweight": "bold", "style": "italic", "color": INK}),
            (" protein (51-aa windows)", {"fontsize": 6.45, "fontweight": "bold", "color": INK}),
        ],
        va="top",
    )

    # Vertical alignment band (exact match) and hatched overlap band (shifted residual window).
    ax_s.add_patch(mpatches.Rectangle(
        (17, 26.8), 27, 17.8, facecolor=TEAL_LIGHT, edgecolor="none", alpha=0.58, zorder=0,
    ))
    ax_s.add_patch(mpatches.Rectangle(
        (61, 26.8), 17, 17.8, facecolor=OVERLAP_FILL, edgecolor="#c48a69",
        linewidth=0.35, hatch="////", alpha=0.50, zorder=0,
    ))
    ax_s.plot([17, 17], [26.8, 44.6], color=TEAL, linewidth=0.55, linestyle=":", zorder=1)
    ax_s.plot([44, 44], [26.8, 44.6], color=TEAL, linewidth=0.55, linestyle=":", zorder=1)

    # Training windows above backbone (left shows x10 copy stack).
    ax_s.text(0, 42.5, "Train", fontsize=6.0, color=TEAL, fontweight="bold", va="center", ha="left")
    for dx, dy, alpha in ((1.8, 1.5, 0.28), (0.9, 0.75, 0.52)):
        ax_s.add_patch(mpatches.Rectangle(
            (17 + dx, 40.4 + dy), 27, 4.2, facecolor=TEAL, edgecolor="none", alpha=alpha, zorder=2,
        ))
    ax_s.add_patch(mpatches.Rectangle(
        (17, 40.4), 27, 4.2, facecolor=TEAL, edgecolor="white", linewidth=0.45, zorder=3,
    ))
    ax_s.scatter(30.5, 42.5, s=8.0, color="white", zorder=4)
    ax_s.text(31.4, 47.0, "×10 copies", fontsize=6.0, color=TEAL, fontweight="bold", ha="center", va="bottom")

    ax_s.add_patch(mpatches.Rectangle(
        (51, 40.4), 27, 4.2, facecolor=TEAL, edgecolor="white", linewidth=0.45, zorder=3,
    ))
    ax_s.scatter(64.5, 42.5, s=8.0, color="white", zorder=4)

    # Protein backbone bar (N to C) with central lysine (K) pins.
    ax_s.add_patch(mpatches.Rectangle(
        (7.5, 34.1), 85.0, 3.2, facecolor="#cbd5e1", edgecolor="#94a3b8", linewidth=0.55, zorder=2,
    ))
    ax_s.text(2.8, 35.7, "N", fontsize=6.0, color=MUTED, ha="center", va="center", fontweight="bold")
    ax_s.text(97.2, 35.7, "C", fontsize=6.0, color=MUTED, ha="center", va="center", fontweight="bold")
    for kx, col in ((30.5, TEAL), (64.5, TEAL), (74.5, SIENNA)):
        ax_s.plot([kx, kx], [33.0, 38.4], color=col, linewidth=0.95, zorder=4)
        ax_s.text(
            kx, 35.7, "K", fontsize=6.0, color="white", ha="center", va="center", fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.06", facecolor=col, edgecolor="none"), zorder=5,
        )

    # Test windows below backbone: exact match (left) and shifted overlapping residual (right).
    ax_s.text(0, 28.9, "Test", fontsize=6.0, color=INK, fontweight="bold", va="center", ha="left")
    ax_s.add_patch(mpatches.Rectangle(
        (17, 26.8), 27, 4.2, facecolor=TEAL, edgecolor="white", linewidth=0.45, zorder=3,
    ))
    ax_s.scatter(30.5, 28.9, s=8.0, color="white", zorder=4)
    ax_s.text(
        26.5, 23.2, f"Exact {exact_n}/{total_n}",
        fontsize=6.3, color=TEAL, fontweight="bold", ha="center", va="top",
    )
    ax_s.text(
        26.5, 17.6, f"({exact_pos}/{total_pos} pos.)",
        fontsize=6.0, color=MUTED, ha="center", va="top",
    )

    ax_s.add_patch(mpatches.Rectangle(
        (61, 26.8), 27, 4.2, facecolor=SIENNA, edgecolor="white", linewidth=0.45, zorder=3,
    ))
    ax_s.scatter(74.5, 28.9, s=8.0, color="white", zorder=4)
    ax_s.text(
        74.0, 23.2, f"Residual {residual_n}/{total_n}",
        fontsize=6.3, color=SIENNA_DARK, fontweight="bold", ha="center", va="top",
    )
    ax_s.text(
        74.0, 17.6, f"({residual_overlap_n}/{residual_n} interval overlap)",
        fontsize=6.0, color=MUTED, ha="center", va="top",
    )

    # Proportional composition strip for the 354 released test rows.
    ex_w = 100.0 * exact_n / total_n
    res_w = 100.0 * residual_n / total_n
    ax_s.add_patch(mpatches.Rectangle((0, 6.2), ex_w, 5.6, facecolor=TEAL, edgecolor="white", linewidth=0.55))
    ax_s.add_patch(mpatches.Rectangle((ex_w, 6.2), res_w, 5.6, facecolor=SIENNA, edgecolor="white", linewidth=0.55))
    ax_s.text(ex_w / 2, 9.0, f"{exact_n}", fontsize=6.4, color="white", fontweight="bold", ha="center", va="center")
    ax_s.text(ex_w + res_w / 2, 9.0, f"{residual_n}", fontsize=6.4, color="white", fontweight="bold", ha="center", va="center")
    ax_s.text(50, 1.4, f"Released test panel ({total_n} rows)", fontsize=6.0, color=MUTED, ha="center", va="bottom")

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
    assert [(int(r["row_idx"]), int(r["true_label"])) for r in scores] == [
        (idx, label) for idx, (_, label) in enumerate(test)
    ]
    if scores and "sequence" in scores[0]:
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
            auc, ci_lo, ci_hi = stratified_bootstrap_auroc_ci95(
                y, p, n_boot=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED
            )
            is_fixed = name == "Training-label lookup" and panel == panel_names[2]
            if is_fixed:
                assert auc == 0.5 and ci_lo == 0.5 and ci_hi == 0.5
            table.append({
                "method": name,
                "subset": panel,
                "rows": len(y),
                "positives": sum(y),
                "auroc": f"{auc:.6f}",
                "auroc_ci95_low": f"{ci_lo:.6f}",
                "auroc_ci95_high": f"{ci_hi:.6f}",
                "bootstrap_draws": BOOTSTRAP_DRAWS,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "interval_type": "fixed_by_construction" if is_fixed else "stratified_bootstrap_95pct",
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
    )


if __name__ == "__main__":
    main()
