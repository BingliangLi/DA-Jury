from __future__ import annotations

from typing import Any

from dajury.config import load_json_schema, load_prompt
from dajury.pipeline.prompts_util import render_template, split_system_user
from dajury.types import BatchRequest, Example, make_custom_id


VALIDATOR_PROMPT_VERSION = "p5"
VALIDATOR_STAGE = "validate"


def build_validate_messages(example: Example, views: dict[str, Any]) -> list[dict[str, str]]:
    template = load_prompt("validator.txt")
    system, user = split_system_user(template)
    user = render_template(
        user,
        {
            "text": example.text,
            "normalization": views.get("literal_normalization", {}).get("text", ""),
            "gloss": views.get("pragmatic_gloss", {}).get("text", ""),
        },
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_validate_request(example: Example, views: dict[str, Any]) -> BatchRequest:
    """Gemini 3.7 Flash view auditor (independent of Luna augmentor)."""
    return BatchRequest(
        custom_id=make_custom_id(
            VALIDATOR_STAGE,
            example.dataset,
            example.split,
            example.example_id,
            "gemini",
            "orig",
            0,
            VALIDATOR_PROMPT_VERSION,
        ),
        messages=build_validate_messages(example, views),
        temperature=0.0,
        max_tokens=768,
        response_schema=load_json_schema("validation.json"),
        metadata={
            "example_id": example.example_id,
            "stage": VALIDATOR_STAGE,
            "model_alias": "gemini",
            "dataset": example.dataset,
        },
    )


def compute_acceptance(scores: dict[str, float], thresholds: dict[str, float]) -> tuple[float, bool]:
    values = [
        scores["original_meaning_supported"],
        scores["referent_or_target_preserved"],
        scores["polarity_and_negation_preserved"],
        scores["no_new_factual_information"],
        scores["uncertainty_preserved"],
    ]
    overall = sum(values) / len(values)
    accepted = (
        overall >= thresholds["validator_mean"]
        and scores["referent_or_target_preserved"] >= thresholds["validator_referent"]
        and scores["polarity_and_negation_preserved"] >= thresholds["validator_polarity"]
        and scores["no_new_factual_information"] >= thresholds["validator_no_new_facts"]
    )
    return overall, accepted
