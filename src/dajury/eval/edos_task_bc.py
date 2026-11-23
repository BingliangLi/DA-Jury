"""Local EDOS Task B/C + predeclared overt/stereotypical analysis (no API)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from dajury.config import data_dir, output_dir, results_dir
from dajury.data.edos import read_jsonl
from dajury.io_utils import load_prediction_rows


# Predeclared in research_spec.md — do not invent new labels.
TASK_B_CATEGORIES = (
    "1. threats, plans to harm and incitement",
    "2. derogation",
    "3. animosity",
    "4. prejudiced discussions",
    "none",
)

OVERT_VECTORS = {
    "2.2 aggressive and emotive attacks",
    "3.1 casual use of gendered slurs, profanities, and insults",
}
STEREOTYPICAL_VECTORS = {
    "2.1 descriptive attacks",
    "3.2 immutable gender differences and gender stereotypes",
}
OVERT_CATEGORIES = {"1. threats, plans to harm and incitement"}
STEREOTYPICAL_CATEGORIES = {"4. prejudiced discussions"}


def _binomial_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    se = math.sqrt(p * (1 - p) / n)
    return (max(0.0, p - z * se), min(1.0, p + z * se))


def _bucket(meta: dict[str, Any]) -> dict[str, bool]:
    cat = (meta or {}).get("label_category") or "none"
    vec = (meta or {}).get("label_vector") or "none"
    overt = cat in OVERT_CATEGORIES or vec in OVERT_VECTORS
    stereo = cat in STEREOTYPICAL_CATEGORIES or vec in STEREOTYPICAL_VECTORS
    return {"overt_lexical": overt, "stereotypical_contextual": stereo}


def _load_preds(stem: str) -> dict[str, dict[str, Any]]:
    path = output_dir() / "predictions" / f"{stem}_edos_a.jsonl"
    if not path.exists():
        return {}
    return {r["example_id"]: r for r in load_prediction_rows(path)}


def _cell_metrics(
    examples: list[Any],
    preds: dict[str, dict[str, Any]],
    *,
    filter_fn,
) -> dict[str, Any]:
    subset = [ex for ex in examples if filter_fn(ex)]
    n = len(subset)
    if n == 0 or not preds:
        return {"n": 0}
    correct = 0
    sexist_n = 0
    sexist_tp = 0
    for ex in subset:
        row = preds.get(ex.example_id)
        if not row:
            continue
        if row.get("predicted_label") == ex.gold_label:
            correct += 1
        if ex.gold_label == "SEXIST":
            sexist_n += 1
            if row.get("predicted_label") == "SEXIST":
                sexist_tp += 1
    scored = sum(1 for ex in subset if ex.example_id in preds)
    acc = correct / scored if scored else float("nan")
    recall = sexist_tp / sexist_n if sexist_n else float("nan")
    acc_lo, acc_hi = _binomial_ci(correct, scored) if scored else (float("nan"), float("nan"))
    rec_lo, rec_hi = _binomial_ci(sexist_tp, sexist_n) if sexist_n else (float("nan"), float("nan"))
    return {
        "n": scored,
        "n_gold": n,
        "accuracy": acc,
        "accuracy_ci95": [acc_lo, acc_hi],
        "sexist_n": sexist_n,
        "sexist_recall": recall,
        "sexist_recall_ci95": [rec_lo, rec_hi],
    }


def _rescue_regression(
    examples: list[Any],
    method: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    *,
    filter_fn,
) -> dict[str, int]:
    rescue = regression = same = 0
    for ex in examples:
        if not filter_fn(ex):
            continue
        m = method.get(ex.example_id)
        b = baseline.get(ex.example_id)
        if not m or not b:
            continue
        m_ok = m.get("predicted_label") == ex.gold_label
        b_ok = b.get("predicted_label") == ex.gold_label
        if m_ok and not b_ok:
            rescue += 1
        elif b_ok and not m_ok:
            regression += 1
        else:
            same += 1
    return {"rescue": rescue, "regression": regression, "same": same}


def export_edos_task_bc() -> dict[str, Any]:
    examples = read_jsonl(data_dir() / "edos_a" / "test.jsonl")
    methods = {
        "B1_lite": _load_preds("baseline_lite"),
        "B5_hetero": _load_preds("hetero_soft"),
        "M1_da_base": _load_preds("da_base"),
        "M2_da_full": _load_preds("da_full"),
    }

    task_b_counts: dict[str, int] = defaultdict(int)
    task_c_counts: dict[str, int] = defaultdict(int)
    for ex in examples:
        meta = ex.source_metadata or {}
        task_b_counts[meta.get("label_category") or "none"] += 1
        task_c_counts[meta.get("label_vector") or "none"] += 1

    task_b: dict[str, Any] = {}
    for cat in TASK_B_CATEGORIES:
        filt = lambda ex, c=cat: (ex.source_metadata or {}).get("label_category", "none") == c
        cell: dict[str, Any] = {"methods": {}}
        for name, preds in methods.items():
            cell["methods"][name] = _cell_metrics(examples, preds, filter_fn=filt)
            if name.startswith("M") and "B5_hetero" in methods:
                cell["methods"][name]["vs_hetero"] = _rescue_regression(
                    examples, preds, methods["B5_hetero"], filter_fn=filt
                )
            if name.startswith("M2") and "M1_da_base" in methods:
                base = methods["M1_da_base"]
                cell["methods"][name]["vs_base"] = _rescue_regression(
                    examples, preds, base, filter_fn=filt
                )
        task_b[cat] = cell

    grouping: dict[str, Any] = {}
    for bucket_name, predicate in (
        ("overt_lexical", lambda ex: _bucket(ex.source_metadata or {})["overt_lexical"]),
        (
            "stereotypical_contextual",
            lambda ex: _bucket(ex.source_metadata or {})["stereotypical_contextual"],
        ),
        (
            "other_sexist",
            lambda ex: ex.gold_label == "SEXIST"
            and not _bucket(ex.source_metadata or {})["overt_lexical"]
            and not _bucket(ex.source_metadata or {})["stereotypical_contextual"],
        ),
        ("none", lambda ex: (ex.source_metadata or {}).get("label_category", "none") == "none"),
    ):
        cell = {"methods": {}, "n_gold": sum(1 for ex in examples if predicate(ex))}
        for name, preds in methods.items():
            cell["methods"][name] = _cell_metrics(examples, preds, filter_fn=predicate)
            if name.startswith("M") and "B5_hetero" in methods:
                cell["methods"][name]["vs_hetero"] = _rescue_regression(
                    examples, preds, methods["B5_hetero"], filter_fn=predicate
                )
        grouping[bucket_name] = cell

    task_c: dict[str, Any] = {}
    for vec, n in sorted(task_c_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        filt = lambda ex, v=vec: (ex.source_metadata or {}).get("label_vector", "none") == v
        cell = {"n_gold": n, "methods": {}}
        # Skip detailed method inference claims for tiny cells in narrative; still record counts.
        for name, preds in methods.items():
            m = _cell_metrics(examples, preds, filter_fn=filt)
            if n < 30:
                m["skip_inference"] = True
            cell["methods"][name] = m
        task_c[vec] = cell

    out = {
        "mapping": {
            "task_b": list(TASK_B_CATEGORIES),
            "overt_lexical": {
                "categories": sorted(OVERT_CATEGORIES),
                "vectors": sorted(OVERT_VECTORS),
            },
            "stereotypical_contextual": {
                "categories": sorted(STEREOTYPICAL_CATEGORIES),
                "vectors": sorted(STEREOTYPICAL_VECTORS),
            },
            "source": "research_spec.md (predeclared before test deltas)",
        },
        "counts": {"task_b": dict(task_b_counts), "task_c": dict(task_c_counts)},
        "task_b": task_b,
        "task_c": task_c,
        "grouping": grouping,
    }
    dest = results_dir() / "06_diagnostics"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "edos_task_bc.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
