from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from dajury.config import chair_schema_for_dataset, get_experiment_config, get_task_config, load_prompt
from dajury.pipeline.prompts_util import render_template, split_system_user
from dajury.types import BatchRequest, Example, make_custom_id


def shuffle_jurors(example_id: str, jury_records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    digest = hashlib.sha256(f"{seed}:{example_id}".encode()).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    shuffled = jury_records.copy()
    rng.shuffle(shuffled)
    for i, record in enumerate(shuffled, start=1):
        record["juror_id"] = f"Juror_{i}"
    return shuffled


def build_chair_messages(example: Example, payload: dict[str, Any]) -> list[dict[str, str]]:
    task = get_task_config(example.dataset)
    template = load_prompt("chair_v1.txt")
    system, user = split_system_user(template)
    cfg = get_experiment_config()
    jury_records = shuffle_jurors(example.example_id, payload["jury_records"], cfg.chair_shuffle_seed)
    user = render_template(
        user,
        {
            "task_name": task.task_name,
            "label_rubric": task.label_rubric.strip(),
            "text": example.text,
            "views": json.dumps(payload.get("accepted_views", []), indent=2),
            "randomized_jury_records": json.dumps(jury_records, indent=2),
            "valid_label": task.labels[-1],
            "label_1": task.labels[0],
            "label_2": task.labels[1],
        },
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_chair_request(example: Example, payload: dict[str, Any]) -> BatchRequest:
    cfg = get_experiment_config()
    return BatchRequest(
        custom_id=make_custom_id(
            "chair", example.dataset, example.split, example.example_id,
            "gemini", "jury", 0, cfg.prompt_version,
        ),
        messages=build_chair_messages(example, payload),
        temperature=cfg.temperatures["chair"],
        response_schema=chair_schema_for_dataset(example.dataset),
        metadata={
            "example_id": example.example_id,
            "stage": "chair",
            "model_alias": "gemini",
            "dataset": example.dataset,
        },
    )
