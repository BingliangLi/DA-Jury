from __future__ import annotations

from collections import Counter
from typing import Any

from dajury.pipeline.aggregate import argmax_label, weighted_prediction
from dajury.pipeline.juror import normalize_probabilities


def heterogeneous_soft_vote(juror_probs: dict[str, dict[str, float]], labels: list[str]) -> dict[str, float]:
    n = len(juror_probs)
    if n == 0:
        return {l: 1.0 / len(labels) for l in labels}
    weights = {k: 1.0 / n for k in juror_probs}
    return weighted_prediction(juror_probs, weights, labels)


def heterogeneous_majority_vote(juror_probs: dict[str, dict[str, float]], labels: list[str]) -> str:
    votes = [argmax_label(probs) for probs in juror_probs.values()]
    counts = Counter(votes)
    return counts.most_common(1)[0][0]


def self_consistency_aggregate(samples: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    probs_list = [normalize_probabilities(s, labels) for s in samples]
    soft = {l: 0.0 for l in labels}
    for probs in probs_list:
        for label in labels:
            soft[label] += probs.get(label, 0.0)
    soft = {l: soft[l] / max(len(probs_list), 1) for l in labels}
    majority_votes = [argmax_label(p) for p in probs_list]
    majority = Counter(majority_votes).most_common(1)[0][0]
    return {
        "probabilities": soft,
        "label": argmax_label(soft),
        "majority_label": majority,
    }
