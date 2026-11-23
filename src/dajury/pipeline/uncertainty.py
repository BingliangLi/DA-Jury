from __future__ import annotations

import math
from typing import Any

from dajury.pipeline.aggregate import argmax_label


def predictive_entropy(probs: dict[str, float], labels: list[str]) -> float:
    denom = math.log(len(labels)) if len(labels) > 1 else 1.0
    entropy = 0.0
    for label in labels:
        p = max(probs.get(label, 0.0), 1e-12)
        entropy -= p * math.log(p)
    return entropy / denom


def cross_juror_disagreement(juror_distributions: dict[str, dict[str, float]], labels: list[str]) -> float:
    votes = [argmax_label(probs) for probs in juror_distributions.values()]
    if not votes:
        return 0.0
    counts: dict[str, int] = {}
    for vote in votes:
        counts[vote] = counts.get(vote, 0) + 1
    majority = max(counts.values())
    n = len(votes)
    return 1.0 - majority / n


def view_instability(d_values: dict[str, float]) -> float:
    if not d_values:
        return 0.0
    return sum(d / math.log(2) for d in d_values.values()) / len(d_values)


def composite_uncertainty(
    probs: dict[str, float],
    juror_distributions: dict[str, dict[str, float]],
    d_values: dict[str, float],
    labels: list[str],
) -> dict[str, float]:
    u_h = predictive_entropy(probs, labels)
    u_j = cross_juror_disagreement(juror_distributions, labels)
    u_v = view_instability(d_values)
    u = (u_h + u_j + u_v) / 3.0
    return {"U_H": u_h, "U_J": u_j, "U_V": u_v, "U": u}
