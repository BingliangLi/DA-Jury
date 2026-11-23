from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from dajury.types import (
    ExperimentConfig,
    TaskConfig,
    load_experiment_config,
    load_models_config,
    load_task_config,
    sha256_hex,
)


@lru_cache(maxsize=1)
def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_env() -> None:
    env_path = project_root() / ".env"
    if env_path.exists():
        load_dotenv(env_path)


def get_env(key: str, default: str | None = None) -> str:
    load_env()
    value = os.getenv(key, default)
    if value is None:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value


def data_dir() -> Path:
    load_env()
    path = Path(os.getenv("DAJURY_DATA_DIR", project_root() / "data"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def output_dir() -> Path:
    load_env()
    path = Path(os.getenv("DAJURY_OUTPUT_DIR", project_root() / "outputs"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_dir() -> Path:
    path = project_root() / "Experiment Results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_id() -> str:
    load_env()
    return os.getenv("DAJURY_RUN_ID", "main_v1")


def get_task_config(dataset: str) -> TaskConfig:
    return load_task_config(project_root(), dataset)


def get_experiment_config() -> ExperimentConfig:
    return load_experiment_config(project_root())


def get_models_config() -> dict:
    return load_models_config(project_root())


def load_prompt(name: str) -> str:
    path = project_root() / "prompts" / name
    return path.read_text(encoding="utf-8")


def load_json_schema(name: str) -> dict:
    path = project_root() / "schemas" / name
    return json.loads(path.read_text(encoding="utf-8"))


def prompt_hash(name: str) -> str:
    return sha256_hex(load_prompt(name))


def juror_schema_for_dataset(dataset: str) -> dict:
    if dataset == "edos_a":
        return load_json_schema("juror_edos.json")
    return load_json_schema("juror_irony.json")


def chair_schema_for_dataset(dataset: str) -> dict:
    if dataset == "edos_a":
        return load_json_schema("chair_edos.json")
    return load_json_schema("chair_irony.json")
