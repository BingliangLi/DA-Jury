from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from dajury.config import get_task_config, output_dir, results_dir
from dajury.eval.bootstrap import holm_correction, mcnemar_exact, paired_bootstrap
from dajury.eval.metrics import (
    aurc,
    calibration_metrics,
    coverage_accuracy,
    error_detection_metrics,
    normalized_primary,
    primary_score,
)
from dajury.eval.costs import summarize_costs
from dajury.eval.diagnostics import export_diagnostics, export_provenance
from dajury.io_utils import load_prediction_rows
from dajury.pipeline.uncertainty import predictive_entropy


def positive_label(dataset: str) -> str:
    return "SEXIST" if dataset == "edos_a" else "IRONY"


def ensure_row_uncertainty(row: dict, dataset: str) -> dict:
    """Attach entropy-based U from a method's own probabilities when missing (B1–B5)."""
    uncertainty = row.get("uncertainty")
    if isinstance(uncertainty, dict) and "U" in uncertainty:
        return row
    labels = get_task_config(dataset).labels
    probs = row.get("probabilities") or {}
    u_h = predictive_entropy(probs, labels)
    out = dict(row)
    out["uncertainty"] = {"U_H": u_h, "U_J": 0.0, "U_V": 0.0, "U": u_h}
    return out


def align_by_example_id(
    left: list[dict],
    right: list[dict],
) -> tuple[list[dict], list[dict]]:
    right_by_id = {r["example_id"]: r for r in right}
    left_aligned = []
    right_aligned = []
    for row in left:
        other = right_by_id.get(row["example_id"])
        if other is None or row.get("gold_label") is None:
            continue
        left_aligned.append(row)
        right_aligned.append(other)
    return left_aligned, right_aligned


def evaluate_method(rows: list[dict], dataset: str) -> dict:
    rows = [ensure_row_uncertainty(r, dataset) for r in rows]
    y_true = [r["gold_label"] for r in rows if r.get("gold_label")]
    y_pred = [r["predicted_label"] for r in rows if r.get("gold_label")]
    uncertainties = [r.get("uncertainty", {}).get("U", 0.0) for r in rows if r.get("gold_label")]
    errors = [int(p != t) for p, t in zip(y_pred, y_true)]
    pos = positive_label(dataset)
    prob_pos = [r.get("probabilities", {}).get(pos, 0.0) for r in rows if r.get("gold_label")]
    metrics = primary_score(y_true, y_pred, dataset)
    metrics.update(error_detection_metrics(uncertainties, errors))
    metrics["aurc"] = aurc(uncertainties, errors)
    metrics.update(calibration_metrics(y_true, prob_pos, pos))
    for cov in (1.0, 0.9, 0.8):
        cov_metrics = coverage_accuracy(y_true, y_pred, uncertainties, cov, dataset)
        prefix = f"coverage_{int(cov*100)}"
        metrics[f"{prefix}_macro_f1"] = cov_metrics["macro_f1"]
        metrics[f"{prefix}_accuracy"] = cov_metrics["accuracy"]
    return metrics


def _paired_stats(name: str, left: list[dict], right: list[dict], dataset: str, stats: dict) -> None:
    left_a, right_a = align_by_example_id(left, right)
    if not left_a:
        return
    y_true = [r["gold_label"] for r in left_a]
    y_left = [r["predicted_label"] for r in left_a]
    y_right = [r["predicted_label"] for r in right_a]
    stats[name] = paired_bootstrap(y_true, y_left, y_right, dataset=dataset)
    stats[f"mcnemar_{name}"] = mcnemar_exact(
        [a == t for a, t in zip(y_left, y_true)],
        [b == t for b, t in zip(y_right, y_true)],
    )
    stats[f"{name}_n_aligned"] = len(left_a)


def export_all() -> None:
    pred_dir = output_dir() / "predictions"
    results = results_dir()
    for sub in (
        "00_pilot", "01_predictions", "02_metrics", "03_statistics",
        "04_reliability", "05_cost", "06_diagnostics", "07_figures", "08_provenance",
    ):
        (results / sub).mkdir(parents=True, exist_ok=True)

    main_rows = []
    ablation_rows = []
    all_metrics: dict[str, dict] = {}

    methods = [
        ("B1_lite", "baseline_lite"),
        ("B2_luna", "baseline_luna"),
        ("B3_haiku", "baseline_haiku"),
        ("B4_self_consistency", "self_consistency"),
        ("B5_hetero", "hetero_soft"),
        ("M1_da_base", "da_base"),
        ("M2_da_full", "da_full"),
        ("A1_no_views", "ablation_no_views"),
        ("A2_equal_weights", "ablation_equal_weights"),
        ("A3_no_chair", "ablation_no_chair"),
    ]

    for dataset in ("edos_a", "tweeteval_irony"):
        for display, fname in methods:
            path = pred_dir / f"{fname}_{dataset}.jsonl"
            if not path.exists():
                continue
            rows = [ensure_row_uncertainty(r, dataset) for r in load_prediction_rows(path)]
            metrics = evaluate_method(rows, dataset)
            key = f"{display}_{dataset}"
            all_metrics[key] = metrics
            row = {
                "method": display,
                "dataset": dataset,
                **metrics,
            }
            if display.startswith("A"):
                ablation_rows.append(row)
            else:
                main_rows.append(row)

            out_pred = results / "01_predictions" / f"{display}_{dataset}.jsonl"
            out_pred.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )

    main_df = pd.DataFrame(main_rows)
    ablation_df = pd.DataFrame(ablation_rows)
    main_df.to_csv(results / "02_metrics" / "main_table.csv", index=False)
    ablation_df.to_csv(results / "02_metrics" / "ablation_table.csv", index=False)
    (results / "02_metrics" / "all_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    stats: dict = {}
    for dataset in ("edos_a", "tweeteval_irony"):
        full = load_prediction_rows(pred_dir / f"da_full_{dataset}.jsonl") if (pred_dir / f"da_full_{dataset}.jsonl").exists() else []
        hetero = load_prediction_rows(pred_dir / f"hetero_soft_{dataset}.jsonl") if (pred_dir / f"hetero_soft_{dataset}.jsonl").exists() else []
        sc = load_prediction_rows(pred_dir / f"self_consistency_{dataset}.jsonl") if (pred_dir / f"self_consistency_{dataset}.jsonl").exists() else []
        base = load_prediction_rows(pred_dir / f"da_base_{dataset}.jsonl") if (pred_dir / f"da_base_{dataset}.jsonl").exists() else []

        if full and hetero:
            _paired_stats(f"full_vs_hetero_{dataset}", full, hetero, dataset, stats)
        if full and sc:
            _paired_stats(f"full_vs_sc_{dataset}", full, sc, dataset, stats)
        if full and base:
            _paired_stats(f"full_vs_base_{dataset}", full, base, dataset, stats)
        if base and hetero:
            _paired_stats(f"base_vs_hetero_{dataset}", base, hetero, dataset, stats)

    pvals = {k: v["p_value"] for k, v in stats.items() if k.startswith("mcnemar")}
    if pvals:
        stats["holm"] = holm_correction(pvals)
    (results / "03_statistics" / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    reliability = {
        key: {
            k: v
            for k, v in metrics.items()
            if k in {
                "error_auroc", "error_auprc", "aurc", "brier", "nll", "ece",
                "coverage_100_macro_f1", "coverage_90_macro_f1", "coverage_80_macro_f1",
                "coverage_100_accuracy", "coverage_90_accuracy", "coverage_80_accuracy",
            }
        }
        for key, metrics in all_metrics.items()
    }
    (results / "04_reliability" / "reliability.json").write_text(json.dumps(reliability, indent=2), encoding="utf-8")

    costs = summarize_costs()
    (results / "05_cost" / "cost_summary.json").write_text(json.dumps(costs, indent=2), encoding="utf-8")

    export_diagnostics()
    export_provenance()
    from dajury.eval.edos_task_bc import export_edos_task_bc

    export_edos_task_bc()

    _write_figures(main_df, results / "07_figures")
    _write_readme(results)


def _write_figures(main_df: pd.DataFrame, out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if main_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for dataset in main_df["dataset"].unique():
        subset = main_df[main_df["dataset"] == dataset]
        if "aurc" in subset.columns:
            ax.scatter(subset["method"], subset["aurc"], label=dataset)
    ax.set_title("AURC by Method")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "aurc_by_method.png")
    plt.close(fig)

    pred_dir = output_dir() / "predictions"
    fig, ax = plt.subplots(figsize=(8, 5))
    from dajury.eval.metrics import risk_coverage_curve

    for method, fname, label in (
        ("B5_hetero", "hetero_soft", "Hetero vote"),
        ("M1_da_base", "da_base", "DA-Jury Base"),
        ("M2_da_full", "da_full", "DA-Jury Full"),
    ):
        for dataset in ("edos_a", "tweeteval_irony"):
            path = pred_dir / f"{fname}_{dataset}.jsonl"
            if not path.exists():
                continue
            rows = [ensure_row_uncertainty(r, dataset) for r in load_prediction_rows(path)]
            y_true = [r["gold_label"] for r in rows]
            y_pred = [r["predicted_label"] for r in rows]
            u = [r.get("uncertainty", {}).get("U", 0.0) for r in rows]
            errors = [int(p != t) for p, t in zip(y_pred, y_true)]
            cov, risk = risk_coverage_curve(u, errors)
            ax.plot(cov, risk, label=f"{label} ({dataset})")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk (error rate)")
    ax.set_title("Risk-Coverage Curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "risk_coverage.png")
    plt.close(fig)


def _write_readme(results: Path) -> None:
    text = """# DA-Jury Experiment Results

This folder contains the complete experimental output for the DA-Jury study.

## Contents
- `00_pilot/` — pilot go/no-go report and frozen prompt hashes
- `01_predictions/` — per-method prediction JSONL files
- `02_metrics/` — main and ablation tables
- `03_statistics/` — bootstrap CIs, McNemar, Holm correction (joined by example_id)
- `04_reliability/` — uncertainty and selective prediction artifacts
- `05_cost/` — actual OpenRouter cost ledger summaries
- `06_diagnostics/` — view acceptance, JSD, rescue/regression counts
- `07_figures/` — risk-coverage and cost plots
- `08_provenance/` — prompt hashes, dataset SHA-256, run notes
"""
    (results / "README.md").write_text(text, encoding="utf-8")
    freeze_path = results / "08_provenance" / "run_notes.json"
    notes = {}
    if freeze_path.exists():
        notes = json.loads(freeze_path.read_text(encoding="utf-8"))
    notes.update(
        {
            "inference_mode": "concurrent_sync",
            "reason": "OpenRouter Batch API remained in_progress with 0 completions; reported results use family-matched non-batch slugs with request caching.",
            "self_consistency_model": notes.get("self_consistency_model", "haiku"),
            "chair_model": "google/gemini-3.7-flash",
            "chair_top_fraction": 0.20,
            "prompt_version": notes.get("prompt_version", "p3"),
            "n_test": {"edos_a": 4000, "tweeteval_irony": 784},
            "paired_tests": "aligned by example_id",
        }
    )
    freeze_path.write_text(json.dumps(notes, indent=2), encoding="utf-8")
