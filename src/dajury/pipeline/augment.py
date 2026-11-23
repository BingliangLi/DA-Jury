from __future__ import annotations

from dajury.config import get_experiment_config, get_task_config, load_json_schema, load_prompt
from dajury.pipeline.prompts_util import render_template, split_system_user
from dajury.types import BatchRequest, Example, TaskConfig, make_custom_id


def build_augment_messages(example: Example, task: TaskConfig) -> list[dict[str, str]]:
    template = load_prompt("augmentor_v1.txt")
    system, user = split_system_user(template)
    user = render_template(
        user,
        {
            "task_name": task.task_name,
            "task_definition": task.task_definition.strip(),
            "text": example.text,
        },
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_augment_request(example: Example, *, model_alias: str = "luna") -> BatchRequest:
    cfg = get_experiment_config()
    task = get_task_config(example.dataset)
    return BatchRequest(
        custom_id=make_custom_id(
            "augment", example.dataset, example.split, example.example_id,
            model_alias, "orig", 0, cfg.prompt_version,
        ),
        messages=build_augment_messages(example, task),
        temperature=cfg.temperatures["augment"],
        max_tokens=1024,
        response_schema=load_json_schema("semantic_views.json"),
        metadata={"example_id": example.example_id, "stage": "augment"},
    )
