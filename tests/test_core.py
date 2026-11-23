import math

from dajury.pipeline.aggregate import (
    aggregate_views,
    compute_reliability,
    compute_weights,
    jsd,
)
from dajury.pipeline.uncertainty import composite_uncertainty
from dajury.pipeline.validate import compute_acceptance
from dajury.types import make_custom_id, parse_custom_id


def test_custom_id_roundtrip():
    cid = make_custom_id("juror", "edos_a", "test", "000001", "lite", "original", 0, "p3")
    parsed = parse_custom_id(cid)
    assert parsed["stage"] == "juror"
    assert parsed["example_id"] == "000001"


def test_validation_acceptance():
    scores = {
        "original_meaning_supported": 0.9,
        "referent_or_target_preserved": 0.85,
        "polarity_and_negation_preserved": 0.88,
        "no_new_factual_information": 0.95,
        "uncertainty_preserved": 0.8,
    }
    thresholds = {
        "validator_mean": 0.80,
        "validator_referent": 0.70,
        "validator_polarity": 0.70,
        "validator_no_new_facts": 0.70,
    }
    overall, accepted = compute_acceptance(scores, thresholds)
    assert accepted
    assert overall >= 0.80


def test_jsd_identical_zero():
    p = {"A": 0.7, "B": 0.3}
    assert jsd(p, p, ["A", "B"]) == 0.0


def test_reliability_and_weights():
    labels = ["A", "B"]
    original = {"A": 0.9, "B": 0.1}
    aux = [(1.0, {"A": 0.85, "B": 0.15})]
    r_j, d_j = compute_reliability(original, aux, labels)
    assert 0.0 <= r_j <= 1.0
    weights = compute_weights({"j1": r_j}, epsilon=0.1)
    assert abs(sum(weights.values()) - 1.0) < 1e-9


def test_aggregate_views_original_dominates():
    labels = ["A", "B"]
    q = aggregate_views([(1.0, {"A": 1.0, "B": 0.0}), (0.5, {"A": 0.0, "B": 1.0})], labels)
    assert q["A"] > q["B"]


def test_uncertainty_range():
    labels = ["A", "B"]
    probs = {"A": 0.5, "B": 0.5}
    jurors = {"j1": {"A": 1.0, "B": 0.0}, "j2": {"A": 0.0, "B": 1.0}, "j3": {"A": 0.5, "B": 0.5}}
    u = composite_uncertainty(probs, jurors, {"j1": 0.2, "j2": 0.3, "j3": 0.1}, labels)
    assert 0.0 <= u["U"] <= 1.0
    assert abs(u["U_J"] - 1 / 3) < 1e-9
