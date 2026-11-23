from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from dajury.config import output_dir


REPORTED_MODELS = {"luna", "lite", "haiku", "gemini"}


def summarize_costs() -> dict:
    ledger_path = output_dir() / "provenance" / "request_ledger.jsonl"
    if not ledger_path.exists():
        return {"total_cost": 0.0, "total_requests": 0, "by_stage": {}, "by_model": {}}
    total_cost = 0.0
    total_requests = 0
    by_stage: dict[str, float] = defaultdict(float)
    by_model: dict[str, float] = defaultdict(float)
    seen: set[str] = set()
    with ledger_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = rec.get("custom_id")
            if cid in seen:
                continue
            seen.add(cid)
            stage = rec.get("stage", "unknown")
            model_alias = rec.get("model_alias", "unknown")
            if model_alias not in REPORTED_MODELS:
                continue
            if stage == "chair_g":
                stage = "chair"
            if stage == "validate2":
                stage = "validate"
            cost = rec.get("usage_cost") or 0.0
            total_cost += cost
            total_requests += 1
            by_stage[stage] += cost
            by_model[model_alias] += cost
    return {
        "total_cost": total_cost,
        "total_requests": total_requests,
        "by_stage": dict(by_stage),
        "by_model": dict(by_model),
        "cost_per_1k": (total_cost / total_requests * 1000) if total_requests else 0.0,
    }


def pricing_snapshot() -> dict:
    return {
        "luna_batch": {"input_per_1m": 0.10, "output_per_1m": 0.60},
        "lite_batch": {"input_per_1m": 0.15, "output_per_1m": 1.25},
        "haiku_batch": {"input_per_1m": 0.50, "output_per_1m": 2.50},
        "gemini_batch": {"input_per_1m": 0.1875, "output_per_1m": 0.9375},
        "note": "Planning snapshot only; actual results use usage.cost from ledger.",
    }
