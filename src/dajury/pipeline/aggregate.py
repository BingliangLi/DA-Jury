from __future__ import annotations

import math
from typing import Any

import numpy as np


def jsd(p: dict[str, float], q: dict[str, float], labels: list[str]) -> float:
    p_arr = np.array([p.get(l, 0.0) for l in labels], dtype=float)
    q_arr = np.array([q.get(l, 0.0) for l in labels], dtype=float)
    p_arr = p_arr / max(p_arr.sum(), 1e-12)
    q_arr = q_arr / max(q_arr.sum(), 1e-12)
    m = 0.5 * (p_arr + q_arr)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * kl(p_arr, m) + 0.5 * kl(q_arr, m)


def aggregate_views(
    view_probs: list[tuple[float, dict[str, float]]],
    labels: list[str],
) -> dict[str, float]:
    total_weight = sum(w for w, _ in view_probs)
    if total_weight <= 0:
        return {l: 1.0 / len(labels) for l in labels}
    agg = {l: 0.0 for l in labels}
    for weight, probs in view_probs:
        for label in labels:
            agg[label] += weight * probs.get(label, 0.0)
    return {l: agg[l] / total_weight for l in labels}


def compute_reliability(
    original: dict[str, float],
    aux_views: list[tuple[float, dict[str, float]]],
    labels: list[str],
) -> tuple[float, float]:
    if not aux_views:
        return 0.0, math.log(2)
    weighted_jsd = 0.0
    total_weight = 0.0
    for weight, probs in aux_views:
        weighted_jsd += weight * jsd(original, probs, labels)
        total_weight += weight
    if total_weight <= 0:
        return 0.0, math.log(2)
    d_j = weighted_jsd / total_weight
    r_j = 1.0 - d_j / math.log(2)
    return r_j, d_j


def compute_weights(reliabilities: dict[str, float], epsilon: float = 0.1) -> dict[str, float]:
    if all(abs(r - reliabilities[list(reliabilities.keys())[0]]) < 1e-9 and r == 0.0 for r in reliabilities.values()):
        n = len(reliabilities)
        return {k: 1.0 / n for k in reliabilities}
    raw = {k: epsilon + max(r, 0.0) for k, r in reliabilities.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def weighted_prediction(
    juror_distributions: dict[str, dict[str, float]],
    weights: dict[str, float],
    labels: list[str],
) -> dict[str, float]:
    agg = {l: 0.0 for l in labels}
    for juror, probs in juror_distributions.items():
        w = weights.get(juror, 0.0)
        for label in labels:
            agg[label] += w * probs.get(label, 0.0)
    return agg


def argmax_label(probs: dict[str, float]) -> str:
    return max(probs.items(), key=lambda kv: kv[1])[0]
