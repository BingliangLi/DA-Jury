from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)


def primary_score(y_true: list[str], y_pred: list[str], dataset: str) -> dict[str, float]:
    labels = sorted(set(y_true) | set(y_pred))
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    metrics: dict[str, float] = {"macro_f1": float(macro_f1), "accuracy": float(acc)}
    if dataset == "tweeteval_irony":
        irony_f1 = f1_score(y_true, y_pred, labels=["IRONY"], average="macro", zero_division=0)
        metrics["irony_class_f1"] = float(f1_score(
            [1 if y == "IRONY" else 0 for y in y_true],
            [1 if y == "IRONY" else 0 for y in y_pred],
            zero_division=0,
        ))
    return metrics


def normalized_primary(metrics: dict[str, float], dataset: str) -> float:
    if dataset == "tweeteval_irony":
        return metrics.get("irony_class_f1", metrics.get("macro_f1", 0.0))
    return metrics.get("macro_f1", 0.0)


def error_detection_metrics(uncertainties: list[float], errors: list[int]) -> dict[str, float]:
    if len(set(errors)) < 2:
        return {"error_auroc": float("nan"), "error_auprc": float("nan")}
    return {
        "error_auroc": float(roc_auc_score(errors, uncertainties)),
        "error_auprc": float(average_precision_score(errors, uncertainties)),
    }


def risk_coverage_curve(uncertainties: list[float], errors: list[int]) -> tuple[list[float], list[float]]:
    order = np.argsort(uncertainties)
    n = len(errors)
    coverages = []
    risks = []
    for k in range(1, n + 1):
        idx = order[:k]
        coverage = k / n
        risk = float(np.mean([errors[i] for i in idx]))
        coverages.append(coverage)
        risks.append(risk)
    return coverages, risks


def aurc(uncertainties: list[float], errors: list[int]) -> float:
    coverages, risks = risk_coverage_curve(uncertainties, errors)
    if len(coverages) < 2:
        return float(risks[0]) if risks else 0.0
    area = 0.0
    for i in range(1, len(coverages)):
        width = coverages[i] - coverages[i - 1]
        height = 0.5 * (risks[i] + risks[i - 1])
        area += width * height
    return float(area)


def coverage_accuracy(
    y_true: list[str],
    y_pred: list[str],
    uncertainties: list[float],
    coverage: float,
    dataset: str,
) -> dict[str, float]:
    n = len(y_true)
    keep = int(round(n * coverage))
    order = np.argsort(uncertainties)
    idx = order[:keep]
    subset_true = [y_true[i] for i in idx]
    subset_pred = [y_pred[i] for i in idx]
    metrics = primary_score(subset_true, subset_pred, dataset)
    metrics["coverage"] = coverage
    return metrics


def calibration_metrics(y_true: list[str], prob_pos: list[float], positive_label: str) -> dict[str, float]:
    y_bin = np.array([1 if y == positive_label else 0 for y in y_true])
    p = np.clip(np.array(prob_pos), 1e-6, 1 - 1e-6)
    brier = float(brier_score_loss(y_bin, p))
    nll = float(log_loss(y_bin, p, labels=[0, 1]))
    n_bins = 10
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1])
        if not np.any(mask):
            continue
        acc = float(np.mean(y_bin[mask] == (p[mask] >= 0.5)))
        conf = float(np.mean(p[mask]))
        ece += np.mean(mask) * abs(acc - conf)
    return {"brier": brier, "nll": nll, "ece": float(ece)}
