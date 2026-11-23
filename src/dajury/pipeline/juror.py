from __future__ import annotations

from typing import Any

from dajury.config import get_experiment_config, get_task_config, juror_schema_for_dataset, load_prompt
from dajury.pipeline.prompts_util import render_template, split_system_user
from dajury.types import BatchRequest, Example, make_custom_id


def build_juror_messages(
    example: Example,
    view_text: str,
    view_type: str,
) -> list[dict[str, str]]:
    task = get_task_config(example.dataset)
    template = load_prompt("juror_v1.txt")
    system, user = split_system_user(template)
    user = render_template(
        user,
        {
            "task_name": task.task_name,
            "label_rubric": task.label_rubric.strip(),
            "view_text": view_text,
            "view_type": view_type,
            "valid_label": task.labels[-1],
            "label_1": task.labels[0],
            "label_2": task.labels[1],
        },
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_juror_request(
    example: Example,
    *,
    model_alias: str,
    view: str,
    view_text: str,
    rep: int = 0,
    stage: str = "juror",
    temperature: float | None = None,
) -> BatchRequest:
    cfg = get_experiment_config()
    temp = cfg.temperatures["juror"] if temperature is None else temperature
    view_type_map = {
        "original": "original",
        "literal": "literal_normalization",
        "pragmatic": "pragmatic_gloss",
    }
    return BatchRequest(
        custom_id=make_custom_id(
            stage, example.dataset, example.split, example.example_id,
            model_alias, view, rep, cfg.prompt_version,
        ),
        messages=build_juror_messages(example, view_text, view_type_map.get(view, view)),
        temperature=temp,
        response_schema=juror_schema_for_dataset(example.dataset),
        metadata={
            "example_id": example.example_id,
            "stage": stage,
            "model_alias": model_alias,
            "view": view,
            "rep": rep,
        },
    )


def normalize_probabilities(parsed: dict[str, Any], labels: list[str]) -> dict[str, float]:
    probs = parsed.get("probabilities") or {}
    values = [max(float(probs.get(label, 0.0)), 0.0) for label in labels]
    total = sum(values)
    if total <= 0:
        label = parsed.get("label")
        if label in labels:
            return {l: 1.0 if l == label else 0.0 for l in labels}
        return {l: 1.0 / len(labels) for l in labels}
    return {label: val / total for label, val in zip(labels, values)}
