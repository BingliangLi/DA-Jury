from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class Example(BaseModel):
    dataset: Literal["edos_a", "tweeteval_irony"]
    split: Literal["dev", "test", "train", "validation"]
    example_id: str
    text: str
    gold_label: str | None = None
    gold_label_id: int | None = None
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class RequestRecord(BaseModel):
    custom_id: str
    run_id: str
    stage: str
    dataset: str
    example_id: str
    model_alias: str
    model_slug: str
    prompt_version: str
    prompt_sha256: str
    request_sha256: str
    batch_id: str | None = None
    status: str = "pending"
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_cost: float | None = None
    retry_count: int = 0
    raw_response_path: str | None = None
    parse_status: str = "pending"


class BatchRequest(BaseModel):
    custom_id: str
    messages: list[dict[str, str]]
    temperature: float = 0.0
    max_tokens: int = 512
    response_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BatchManifest(BaseModel):
    manifest_id: str
    run_id: str
    stage: str
    dataset: str
    model_slug: str
    model_alias: str
    batch_id: str | None = None
    status: str = "NEW"
    custom_ids: list[str] = Field(default_factory=list)
    manifest_path: str | None = None
    created_at: str | None = None
    completed_at: str | None = None
    requeue_count: int = 0


class BatchResult(BaseModel):
    custom_id: str
    status_code: int | None = None
    content: str | None = None
    parsed: dict[str, Any] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_cost: float | None = None
    model: str | None = None
    error: str | None = None
    parse_status: str = "pending"


class TaskConfig(BaseModel):
    dataset: str
    task_name: str
    task_definition: str
    labels: list[str]
    label_rubric: str
    primary_metric: str
    official_label_positive: str | None = None


class ExperimentConfig(BaseModel):
    run_id: str
    prompt_version: str
    pilot_seed: int
    bootstrap_seed: int
    chair_shuffle_seed: int
    thresholds: dict[str, float]
    temperatures: dict[str, float]
    self_consistency: dict[str, int]
    batch: dict[str, Any]
    pilot: dict[str, int]


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_task_config(root: Path, dataset: str) -> TaskConfig:
    mapping = {
        "edos_a": "edos_a.yaml",
        "tweeteval_irony": "tweeteval_irony.yaml",
    }
    data = load_yaml(root / "configs" / "tasks" / mapping[dataset])
    return TaskConfig(**data)


def load_experiment_config(root: Path) -> ExperimentConfig:
    data = load_yaml(root / "configs" / "experiment.yaml")
    return ExperimentConfig(**data)


def load_models_config(root: Path) -> dict[str, Any]:
    return load_yaml(root / "configs" / "models.yaml")


def make_custom_id(
    stage: str,
    dataset: str,
    split: str,
    example_id: str,
    model: str,
    view: str,
    rep: int,
    prompt_version: str,
) -> str:
    return f"{stage}|{dataset}|{split}|{example_id}|{model}|{view}|r{rep}|{prompt_version}"


def parse_custom_id(custom_id: str) -> dict[str, str]:
    parts = custom_id.split("|")
    if len(parts) != 8:
        raise ValueError(f"Invalid custom_id: {custom_id}")
    return {
        "stage": parts[0],
        "dataset": parts[1],
        "split": parts[2],
        "example_id": parts[3],
        "model": parts[4],
        "view": parts[5],
        "rep": parts[6],
        "prompt_version": parts[7],
    }
