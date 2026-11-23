#!/usr/bin/env python3
"""Publication paired-effect forest plot (IEEE single-column, 89 mm × 50 mm)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "Experiment Results" / "02_metrics" / "main_table.csv"
STATS_PATH = ROOT / "Experiment Results" / "03_statistics" / "statistics.json"
OUT_PATHS = [
    ROOT / "figs" / "paired_effects.pdf",
    ROOT / "Paper" / "Latex Template" / "paper_source" / "figs" / "paired_effects.pdf",
]

COMPARISONS = (
    "Full − Base",
    "Full − Hetero",
    "Full − Self-cons.",
    "Base − Hetero",
)

COMPARISON_SPECS = (
    ("Full − Base", "M2_da_full", "M1_da_base", "full_vs_base"),
    ("Full − Hetero", "M2_da_full", "B5_hetero", "full_vs_hetero"),
    ("Full − Self-cons.", "M2_da_full", "B4_self_consistency", "full_vs_sc"),
    ("Base − Hetero", "M1_da_base", "B5_hetero", "base_vs_hetero"),
)

DATASET_SPECS = (
    ("edos_a", "EDOS", "macro_f1"),
    ("tweeteval_irony", "Irony", "irony_class_f1"),
)

# Okabe–Ito; marker shape carries the grayscale distinction.
STYLE = {
    "EDOS": {"color": "#0072B2", "marker": "o", "markersize": 4.2},
    "Irony": {"color": "#D55E00", "marker": "s", "markersize": 3.8},
}

DODGE = 0.16


def load_rows() -> tuple[tuple[str, str, float, float, float], ...]:
    with METRICS_PATH.open(encoding="utf-8", newline="") as handle:
        metrics = {
            (row["method"], row["dataset"]): row
            for row in csv.DictReader(handle)
        }
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))

    rows = []
    for comparison, left, right, stats_prefix in COMPARISON_SPECS:
        for dataset, display, metric in DATASET_SPECS:
            left_score = float(metrics[(left, dataset)][metric])
            right_score = float(metrics[(right, dataset)][metric])
            effect = 100.0 * (left_score - right_score)
            interval = stats[f"{stats_prefix}_{dataset}"]
            rows.append(
                (
                    comparison,
                    display,
                    effect,
                    100.0 * float(interval["ci_low"]),
                    100.0 * float(interval["ci_high"]),
                )
            )
    return tuple(rows)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.5,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.2,
            "ytick.major.size": 0.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 9,
            "axes.unicode_minus": False,
        }
    )


def plot(out_path: Path, rows: tuple[tuple[str, str, float, float, float], ...]) -> None:
    configure_style()
    width_in = 89 / 25.4
    height_in = 50 / 25.4
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    fig.set_size_inches(width_in, height_in, forward=False)

    y_at = {name: float(len(COMPARISONS) - 1 - i) for i, name in enumerate(COMPARISONS)}
    offsets = {"EDOS": DODGE, "Irony": -DODGE}

    for name, dataset, mean, lo, hi in rows:
        y = y_at[name] + offsets[dataset]
        sty = STYLE[dataset]
        crosses_zero = lo < 0.0 < hi
        ax.hlines(y, lo, hi, color=sty["color"], linewidth=0.85, zorder=2)
        ax.plot(
            [lo, hi],
            [y, y],
            linestyle="none",
            marker="|",
            markersize=4.0,
            markeredgewidth=0.7,
            color=sty["color"],
            zorder=3,
        )
        ax.plot(
            mean,
            y,
            linestyle="none",
            marker=sty["marker"],
            markersize=sty["markersize"],
            markerfacecolor="white" if crosses_zero else sty["color"],
            markeredgecolor=sty["color"],
            markeredgewidth=0.8,
            zorder=4,
        )

    ax.axvline(0.0, color="0.35", linewidth=0.6, zorder=1)
    ax.set_yticks(list(y_at.values()), labels=list(y_at.keys()))
    ax.set_ylim(-0.55, len(COMPARISONS) - 0.45)
    ax.set_xlim(-1.4, 9.2)
    ax.set_xlabel("Δ primary F1 (pp)")
    ax.xaxis.set_major_locator(MultipleLocator(2.0))
    ax.tick_params(axis="y", length=0, pad=3.0)
    ax.tick_params(axis="x", pad=1.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["bottom"].set_color("0.25")

    handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker=STYLE[ds]["marker"],
            markersize=STYLE[ds]["markersize"] + 0.4,
            markerfacecolor=STYLE[ds]["color"],
            markeredgecolor=STYLE[ds]["color"],
            markeredgewidth=0.7,
            label=label,
        )
        for ds, label in (("EDOS", "EDOS"), ("Irony", "Irony"))
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        borderaxespad=0.0,
        handletextpad=0.35,
        columnspacing=1.4,
        bbox_to_anchor=(0.62, 0.995),
    )

    fig.subplots_adjust(left=0.30, right=0.985, bottom=0.20, top=0.86)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_in, height_in, forward=False)
    fig.savefig(out_path, format="pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main() -> None:
    rows = load_rows()
    for path in OUT_PATHS:
        plot(path, rows)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
