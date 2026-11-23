from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.stats import binomtest


def _binary_macro_f1(true_pos: np.ndarray, pred_pos: np.ndarray) -> float:
    """Macro-F1 for a binary encoding where True is the positive class."""
    f1s = []
    for pos in (True, False):
        y = true_pos == pos
        p = pred_pos == pos
        tp = np.sum(y & p)
        fp = np.sum(~y & p)
        fn = np.sum(y & ~p)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


def _irony_class_f1(true_pos: np.ndarray, pred_pos: np.ndarray) -> float:
    tp = np.sum(true_pos & pred_pos)
    fp = np.sum(~true_pos & pred_pos)
    fn = np.sum(true_pos & ~pred_pos)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 0.0 if (prec + rec) == 0 else float(2 * prec * rec / (prec + rec))


def paired_bootstrap(
    y_true: list[str],
    y_pred_a: list[str],
    y_pred_b: list[str],
    metric_fn: Callable[[list[str], list[str]], float] | None = None,
    *,
    n_samples: int = 10000,
    seed: int = 12345,
    alpha: float = 0.05,
    dataset: str | None = None,
) -> dict[str, float]:
    labels = sorted(set(y_true) | set(y_pred_a) | set(y_pred_b))
    positive = "IRONY" if (dataset == "tweeteval_irony" or "IRONY" in labels) else labels[-1]
    true_pos = np.array([y == positive for y in y_true])
    a_pos = np.array([y == positive for y in y_pred_a])
    b_pos = np.array([y == positive for y in y_pred_b])
    n = len(true_pos)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_samples, n))
    if dataset == "tweeteval_irony":
        diffs = np.array([
            _irony_class_f1(true_pos[i], a_pos[i]) - _irony_class_f1(true_pos[i], b_pos[i])
            for i in idx
        ])
    else:
        diffs = np.array([
            _binary_macro_f1(true_pos[i], a_pos[i]) - _binary_macro_f1(true_pos[i], b_pos[i])
            for i in idx
        ])
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": float(np.quantile(diffs, alpha / 2)),
        "ci_high": float(np.quantile(diffs, 1 - alpha / 2)),
    }


def mcnemar_exact(correct_a: list[bool], correct_b: list[bool]) -> dict[str, float]:
    b = sum(1 for a, bb in zip(correct_a, correct_b) if (not a) and bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if a and (not bb))
    result = binomtest(min(b, c), b + c, 0.5, alternative="two-sided") if (b + c) > 0 else None
    p_value = float(result.pvalue) if result else 1.0
    return {"b": b, "c": c, "p_value": p_value}


def holm_correction(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    prev = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        adj = max(adj, prev)
        adjusted[name] = adj
        prev = adj
    return adjusted
