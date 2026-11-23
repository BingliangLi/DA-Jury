from __future__ import annotations

from typing import Any

from dajury.openrouter.client import OpenRouterClient, extract_message_content, extract_usage, parse_json_content
from dajury.types import BatchResult


class SyncRunner:
    def __init__(self, client: OpenRouterClient | None = None) -> None:
        self.client = client or OpenRouterClient()

    def run_one(
        self,
        *,
        model_slug: str,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> BatchResult:
        response = self.client.chat_completion(
            model=model_slug,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_schema=response_schema,
        )
        content = extract_message_content(response)
        usage = extract_usage(response)
        result = BatchResult(
            custom_id="sync",
            status_code=200,
            content=content,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            usage_cost=usage.get("usage_cost"),
            model=response.get("model"),
        )
        try:
            result.parsed = parse_json_content(content)
            result.parse_status = "ok"
        except Exception as exc:  # noqa: BLE001
            result.error = str(exc)
            result.parse_status = "invalid_json"
            try:
                repair = self.client.chat_completion(
                    model=model_slug,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "Convert the following response into valid JSON matching the required schema. "
                                "Do not change substantive content.\n\n" + content
                            ),
                        }
                    ],
                    temperature=0.0,
                    max_tokens=max_tokens,
                    response_schema=response_schema,
                )
                repaired_content = extract_message_content(repair)
                result.content = repaired_content
                result.parsed = parse_json_content(repaired_content)
                result.parse_status = "repaired"
            except Exception as repair_exc:  # noqa: BLE001
                result.error = f"{exc}; repair_failed={repair_exc}"
        return result
