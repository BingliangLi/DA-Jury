from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

from dajury.config import data_dir, project_root
from dajury.types import Example, sha256_hex


EDOS_LABEL_MAP = {
    "1": "SEXIST",
    "1.0": "SEXIST",
    "sexist": "SEXIST",
    "SEXIST": "SEXIST",
    "0": "NOT_SEXIST",
    "0.0": "NOT_SEXIST",
    "not sexist": "NOT_SEXIST",
    "not_sexist": "NOT_SEXIST",
    "NOT_SEXIST": "NOT_SEXIST",
}

IRONY_LABEL_MAP = {
    0: "NOT_IRONY",
    1: "IRONY",
    "0": "NOT_IRONY",
    "1": "IRONY",
    "not irony": "NOT_IRONY",
    "irony": "IRONY",
}


def _normalize_edos_label(value: object) -> str:
    key = str(value).strip()
    if key not in EDOS_LABEL_MAP:
        raise ValueError(f"Unknown EDOS label: {value}")
    return EDOS_LABEL_MAP[key]


def _normalize_irony_label(value: object) -> tuple[str, int]:
    if isinstance(value, int):
        label_id = value
    else:
        label_id = int(str(value).strip())
    if label_id not in (0, 1):
        raise ValueError(f"Unknown irony label id: {value}")
    return IRONY_LABEL_MAP[label_id], label_id


def load_edos_examples(split: str) -> list[Example]:
    ds = load_dataset("natural-lang-processing/sexismreddit", split=split)
    split_map = {"train": "train", "dev": "validation", "validation": "validation", "test": "test"}
    mapped = split_map.get(split, split)
    examples: list[Example] = []
    for idx, row in enumerate(ds):
        label = _normalize_edos_label(row.get("label_sexist"))
        example_id = str(row.get("rewire_id") or f"{mapped}_{idx:06d}")
        examples.append(
            Example(
                dataset="edos_a",
                split=mapped if mapped != "validation" else "dev",
                example_id=example_id,
                text=str(row.get("text", "")),
                gold_label=label,
                source_metadata={
                    "label_category": row.get("label_category"),
                    "label_vector": row.get("label_vector"),
                },
            )
        )
    return examples


def load_irony_examples(split: str) -> list[Example]:
    ds = load_dataset("cardiffnlp/tweet_eval", "irony", split=split)
    split_map = {"train": "train", "dev": "validation", "validation": "validation", "test": "test"}
    mapped = split_map.get(split, split)
    examples: list[Example] = []
    for idx, row in enumerate(ds):
        label, label_id = _normalize_irony_label(row.get("label"))
        examples.append(
            Example(
                dataset="tweeteval_irony",
                split=mapped if mapped != "validation" else "dev",
                example_id=f"{mapped}_{idx:06d}",
                text=str(row.get("text", "")),
                gold_label=label,
                gold_label_id=label_id,
            )
        )
    return examples


def write_jsonl(examples: list[Example], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")


def read_jsonl(path: Path) -> list[Example]:
    examples: list[Example] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(Example.model_validate_json(line))
    return examples


def prepare_dataset(dataset: str) -> dict[str, int]:
    root = data_dir()
    counts: dict[str, int] = {}
    if dataset == "edos_a":
        for split in ("train", "validation", "test"):
            examples = load_edos_examples(split)
            out_split = "dev" if split == "validation" else split
            path = root / "edos_a" / f"{out_split}.jsonl"
            write_jsonl(examples, path)
            counts[out_split] = len(examples)
        provenance = {
            "source": "natural-lang-processing/sexismreddit",
            "sha256": {
                split: sha256_hex((root / "edos_a" / f"{split if split != 'validation' else 'dev'}.jsonl").read_bytes())
                for split in ("train", "dev", "test")
            },
            "counts": counts,
        }
    else:
        for split in ("train", "validation", "test"):
            examples = load_irony_examples(split)
            out_split = "dev" if split == "validation" else split
            path = root / "tweeteval_irony" / f"{out_split}.jsonl"
            write_jsonl(examples, path)
            counts[out_split] = len(examples)
        provenance = {
            "source": "cardiffnlp/tweet_eval irony",
            "sha256": {
                split: sha256_hex((root / "tweeteval_irony" / f"{split if split != 'validation' else 'dev'}.jsonl").read_bytes())
                for split in ("train", "dev", "test")
            },
            "counts": counts,
        }
    prov_path = root / dataset / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return counts
