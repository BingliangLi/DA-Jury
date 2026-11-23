from __future__ import annotations

import json
import random
from pathlib import Path

from dajury.config import data_dir, get_experiment_config
from dajury.data.edos import read_jsonl, write_jsonl
from dajury.types import Example


def stratified_sample(examples: list[Example], per_class: int, seed: int) -> list[Example]:
    by_label: dict[str, list[Example]] = {}
    for ex in examples:
        label = ex.gold_label or "UNKNOWN"
        by_label.setdefault(label, []).append(ex)
    rng = random.Random(seed)
    selected: list[Example] = []
    for label, items in sorted(by_label.items()):
        if len(items) < per_class:
            raise ValueError(f"Not enough examples for label {label}: need {per_class}, have {len(items)}")
        chosen = rng.sample(items, per_class)
        selected.extend(chosen)
    rng.shuffle(selected)
    return selected


def build_pilot_set() -> dict[str, int]:
    cfg = get_experiment_config()
    seed = cfg.pilot_seed
    per_class = cfg.pilot["edos_dev_per_class"]
    edos_dev = read_jsonl(data_dir() / "edos_a" / "dev.jsonl")
    irony_dev = read_jsonl(data_dir() / "tweeteval_irony" / "dev.jsonl")
    pilot_edos = stratified_sample(edos_dev, per_class, seed)
    pilot_irony = stratified_sample(irony_dev, per_class, seed + 1)
    pilot = pilot_edos + pilot_irony
    out_path = data_dir() / "pilot.jsonl"
    write_jsonl(pilot, out_path)
    meta = {
        "seed": seed,
        "edos_count": len(pilot_edos),
        "irony_count": len(pilot_irony),
        "total": len(pilot),
        "edos_ids": [e.example_id for e in pilot_edos],
        "irony_ids": [e.example_id for e in pilot_irony],
    }
    (data_dir() / "pilot_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"edos": len(pilot_edos), "irony": len(pilot_irony), "total": len(pilot)}
