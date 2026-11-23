#!/usr/bin/env python3
"""Publication risk–coverage figure (IEEE single-column, 89 mm × 50 mm)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "Experiment Results" / "01_predictions"
METRICS_PATH = ROOT / "Experiment Results" / "02_metrics" / "main_table.csv"
OUT_PATHS = [
    ROOT / "figs" / "risk_coverage.pdf",
    ROOT / "Paper" / "Latex Template" / "paper_source" / "figs" / "risk_coverage.pdf",
]

METHODS = (
    ("B5_hetero", "Heterogeneous vote", ":", 1.05, "v"),
    ("M1_da_base", "DA-Jury Base", "--", 1.15, "s"),
    ("M2_da_full", "Full DA-Jury", "-", 1.70, "o"),
)

# Okabe–Ito (colorblind-safe); linestyles remain distinct in grayscale.
COLORS = {
    "B5_hetero": "#000000",
    "M1_da_base": "#D55E00",
    "M2_da_full": "#0072B2",
}

DATASETS = (
    ("edos_a", "(a) EDOS"),
    ("tweeteval_irony", "(b) Irony"),
)

MARK_COVERAGES = (0.80, 0.90, 1.00)

def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_expected_metrics() -> dict[tuple[str, str], dict[str, float]]:
    with METRICS_PATH.open(encoding="utf-8", newline="") as handle:
        return {
            (row["dataset"], row["method"]): {
                "aurc": float(row["aurc"]),
                "coverage_100_accuracy": float(row["coverage_100_accuracy"]),
                "coverage_90_accuracy": float(row["coverage_90_accuracy"]),
                "coverage_80_accuracy": float(row["coverage_80_accuracy"]),
            }
            for row in csv.DictReader(handle)
        }


def risk_coverage_curve(uncertainties: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Match src/dajury/eval/metrics.py exactly, including NumPy's default
    # tie ordering, so marked coverage points reproduce the exported CSV.
    order = np.argsort(uncertainties)
    n = len(errors)
    kept_errors = np.cumsum(errors[order])
    k = np.arange(1, n + 1)
    coverages = k / n
    risks = kept_errors / k
    return coverages, risks


def aurc(coverages: np.ndarray, risks: np.ndarray) -> float:
    # Match src/dajury/eval/metrics.py: trapezoidal area over the evaluated coverages.
    area = 0.0
    for i in range(1, len(coverages)):
        width = float(coverages[i] - coverages[i - 1])
        height = 0.5 * (float(risks[i]) + float(risks[i - 1]))
        area += width * height
    return float(area)


def keep_index(n: int, coverage: float) -> int:
    keep = int(round(n * coverage))
    return max(keep, 1) - 1


def load_curve(method: str, dataset: str) -> dict:
    path = PRED_DIR / f"{method}_{dataset}.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    rows = [r for r in load_rows(path) if r.get("gold_label") is not None]
    y_true = [r["gold_label"] for r in rows]
    y_pred = [r["predicted_label"] for r in rows]
    u = np.array([float(r.get("uncertainty", {}).get("U", 0.0)) for r in rows])
    errors = np.array([int(p != t) for p, t in zip(y_pred, y_true)], dtype=float)
    cov, risk = risk_coverage_curve(u, errors)
    n = len(errors)
    marks = {}
    for c in MARK_COVERAGES:
        i = keep_index(n, c)
        marks[c] = (float(cov[i]), float(risk[i]), 1.0 - float(risk[i]))
    return {
        "coverages": cov,
        "risks": risk,
        "aurc": aurc(cov, risk),
        "marks": marks,
        "n": n,
    }


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.compression": 9,
            "axes.unicode_minus": False,
        }
    )


def verify(curves: dict, expected: dict[tuple[str, str], dict[str, float]]) -> None:
    print("Verification (curve reconstruction vs. final metrics CSV, 3 d.p.):")
    print(f"{'dataset':<18} {'method':<18} {'AURC':>8} {'CSV':>8}  retained acc @ 1.00 / 0.90 / 0.80")
    for dataset, _ in DATASETS:
        for method, label, *_ in METHODS:
            c = curves[(dataset, method)]
            final = expected[(dataset, method)]
            accs = [c["marks"][x][2] for x in (1.00, 0.90, 0.80)]
            csv_accs = [
                final["coverage_100_accuracy"],
                final["coverage_90_accuracy"],
                final["coverage_80_accuracy"],
            ]
            print(
                f"{dataset:<18} {label:<18} {c['aurc']:8.3f} {final['aurc']:8.3f}  "
                + " / ".join(f"{a:.3f}" for a in accs)
                + "  CSV "
                + " / ".join(f"{a:.3f}" for a in csv_accs)
            )


def plot(curves: dict, out_path: Path) -> None:
    configure_style()
    width_in = 89 / 25.4
    height_in = 50 / 25.4
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(width_in, height_in))
    fig.set_size_inches(width_in, height_in, forward=False)

    ymax = 0.0
    for ax, (dataset, title) in zip(axes, DATASETS):
        for method, label, ls, lw, marker in METHODS:
            c = curves[(dataset, method)]
            color = COLORS[method]
            ax.plot(
                c["coverages"],
                c["risks"],
                color=color,
                linestyle=ls,
                linewidth=lw,
                solid_capstyle="round",
                zorder=3 if method == "M2_da_full" else 2,
            )
            mx = [c["marks"][cov][0] for cov in MARK_COVERAGES]
            my = [c["marks"][cov][1] for cov in MARK_COVERAGES]
            ax.plot(
                mx,
                my,
                linestyle="none",
                marker=marker,
                markersize=3.2,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=0.7,
                zorder=4,
            )
            ymax = max(ymax, float(np.max(c["risks"][c["coverages"] >= 0.15])))

        ax.set_title(title, pad=6.0, fontweight="regular")
        ax.set_xlabel("Coverage")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 0.20)
        ax.xaxis.set_major_locator(MultipleLocator(0.25))
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.grid(True, which="major", linewidth=0.3, color="0.82", alpha=1.0)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("0.25")
        ax.tick_params(pad=2.0)

    axes[0].set_ylabel("Risk")
    if ymax > 0.20:
        print(f"Note: curves exceed y=0.20 for coverage>=0.15 (max={ymax:.3f}); clipped.", file=sys.stderr)

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS[method],
            linestyle=ls,
            linewidth=lw,
            marker=marker,
            markersize=3.2,
            markerfacecolor="white",
            markeredgecolor=COLORS[method],
            markeredgewidth=0.7,
            label=label,
        )
        for method, label, ls, lw, marker in METHODS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        borderaxespad=0.0,
        handlelength=2.4,
        handletextpad=0.4,
        columnspacing=1.15,
        bbox_to_anchor=(0.5, 0.995),
    )

    fig.subplots_adjust(left=0.125, right=0.995, bottom=0.24, top=0.80, wspace=0.14)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_in, height_in, forward=False)
    fig.savefig(out_path, format="pdf", bbox_inches=None, pad_inches=0)
    plt.close(fig)


def main() -> None:
    curves = {}
    for dataset, _ in DATASETS:
        for method, *_ in METHODS:
            curves[(dataset, method)] = load_curve(method, dataset)
    verify(curves, load_expected_metrics())
    for path in OUT_PATHS:
        plot(curves, path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
