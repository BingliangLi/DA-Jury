from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
from typing import Any

from dajury.config import output_dir, run_id
from dajury.openrouter.client import OpenRouterClient
from dajury.openrouter.sync_runner import SyncRunner
from dajury.types import BatchRequest, BatchResult, canonical_json, sha256_hex


class ConcurrentSyncRunner:
    """Fallback runner when OpenRouter batch queues are too slow for interactive completion."""

    def __init__(self, max_workers: int = 8, client: OpenRouterClient | None = None) -> None:
        self.sync = SyncRunner(client)
        self.client = self.sync.client
        self.max_workers = max_workers
        self.ledger_path = output_dir() / "provenance" / "request_ledger.jsonl"
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir = output_dir() / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, model_slug: str, req: BatchRequest) -> str:
        payload = {
            "model": model_slug,
            "messages": req.messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "response_schema": req.response_schema,
        }
        return sha256_hex(canonical_json(payload))

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def run_one(self, model_slug: str, req: BatchRequest) -> BatchResult:
        key = self._cache_key(model_slug, req)
        cache_path = self._cache_path(key)
        if cache_path.exists():
            cached = BatchResult.model_validate_json(cache_path.read_text(encoding="utf-8"))
            if cached.parse_status in {"ok", "repaired"}:
                cached.custom_id = req.custom_id
                return cached
        result = self.sync.run_one(
            model_slug=model_slug,
            messages=req.messages,
            response_schema=req.response_schema,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
        result.custom_id = req.custom_id
        if result.parse_status in {"ok", "repaired"}:
            cache_path.write_text(result.model_dump_json(), encoding="utf-8")
        self._append_ledger(req, model_slug, result)
        return result

    def run_many(self, model_slug: str, requests: list[BatchRequest]) -> list[BatchResult]:
        results: dict[str, BatchResult] = {}
        pending = list(requests)
        for attempt in range(5):
            if not pending:
                break
            print(f"  sync batch attempt {attempt + 1}: {len(pending)} pending", flush=True)
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {pool.submit(self.run_one, model_slug, req): req for req in pending}
                for fut in as_completed(futures):
                    try:
                        result = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        req = futures[fut]
                        result = BatchResult(custom_id=req.custom_id, error=str(exc), parse_status="failed")
                    results[result.custom_id] = result
            pending = [
                req for req in requests
                if results.get(req.custom_id, BatchResult(custom_id=req.custom_id)).parse_status not in {"ok", "repaired"}
            ]
            if pending:
                time.sleep(min(30, 2 ** attempt))
        return [results[req.custom_id] for req in requests if req.custom_id in results]

    def _append_ledger(self, req: BatchRequest, model_slug: str, result: BatchResult) -> None:
        meta = req.metadata or {}
        record = {
            "custom_id": req.custom_id,
            "run_id": run_id(),
            "stage": meta.get("stage", "unknown"),
            "dataset": meta.get("dataset", "unknown"),
            "model_alias": meta.get("model_alias", "unknown"),
            "model_slug": model_slug,
            "status": "completed" if result.parse_status == "ok" else "failed",
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "usage_cost": result.usage_cost,
            "parse_status": result.parse_status,
            "mode": "sync_concurrent",
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
