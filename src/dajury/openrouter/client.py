from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from dajury.config import get_env


class OpenRouterClient:
    BASE_URL = "https://openrouter.ai/api/v1"
    BATCH_URL = "https://openrouter.ai/api/beta/batches"

    def __init__(self, timeout: float = 120.0) -> None:
        self.api_key = get_env("OPENROUTER_API_KEY")
        self.timeout = timeout
        self._client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/da-jury",
                "X-Title": "DA-Jury",
            },
        )

    def close(self) -> None:
        self._client.close()

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: dict[str, Any] | None = None,
        max_retries: int = 5,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "dajury_response",
                    "strict": True,
                    "schema": response_schema,
                },
            }
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self._client.post(f"{self.BASE_URL}/chat/completions", json=body)
                if resp.status_code == 429:
                    time.sleep(min(60, 2 ** attempt * 2))
                    continue
                resp.raise_for_status()
                data = resp.json()
                extract_message_content(data)
                return data
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"chat_completion failed after {max_retries} retries: {last_exc}")

    def submit_batch(
        self,
        *,
        endpoint: str,
        model: str,
        requests: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload = {
            "endpoint": endpoint,
            "model": model,
            "requests": requests,
        }
        resp = self._client.post(self.BATCH_URL, json=payload)
        resp.raise_for_status()
        return resp.json()

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        resp = self._client.get(f"{self.BATCH_URL}/{batch_id}")
        resp.raise_for_status()
        return resp.json()

    def poll_batch(
        self,
        batch_id: str,
        *,
        interval: float = 30.0,
        terminal: set[str] | None = None,
        max_wait_seconds: float = 86400.0,
    ) -> dict[str, Any]:
        terminal = terminal or {"completed", "failed", "cancelled", "expired"}
        start = time.time()
        time.sleep(min(5.0, interval))
        while True:
            try:
                batch = self.get_batch(batch_id)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404 and (time.time() - start) < 120:
                    time.sleep(interval)
                    continue
                raise
            status = batch.get("status", "").lower()
            if status in terminal:
                return batch
            if (time.time() - start) > max_wait_seconds:
                raise TimeoutError(f"Batch {batch_id} did not complete within {max_wait_seconds}s")
            time.sleep(interval)


def extract_message_content(response: dict[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("No choices in response")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty message content")
    return content.strip()


def extract_usage(response: dict[str, Any]) -> dict[str, Any]:
    usage = response.get("usage") or {}
    return {
        "input_tokens": usage.get("prompt_tokens") or usage.get("input_tokens"),
        "output_tokens": usage.get("completion_tokens") or usage.get("output_tokens"),
        "usage_cost": usage.get("cost"),
    }


def parse_json_content(content: str) -> dict[str, Any]:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    return json.loads(content)
