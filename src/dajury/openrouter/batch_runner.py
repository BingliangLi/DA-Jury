from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from dajury.config import output_dir, run_id
from dajury.openrouter.client import OpenRouterClient, extract_message_content, extract_usage, parse_json_content
from dajury.types import BatchManifest, BatchRequest, BatchResult, canonical_json, sha256_hex


class BatchRunner:
    def __init__(self, client: OpenRouterClient | None = None) -> None:
        self.client = client or OpenRouterClient()
        self.manifests_dir = output_dir() / "manifests"
        self.raw_dir = output_dir() / "raw"
        self.ledger_path = output_dir() / "provenance" / "request_ledger.jsonl"
        self.manifests_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)

    def submit(
        self,
        *,
        model_slug: str,
        model_alias: str,
        stage: str,
        dataset: str,
        requests: list[BatchRequest],
        endpoint: str = "/v1/chat/completions",
        shard_size: int = 1000,
    ) -> list[BatchManifest]:
        manifests: list[BatchManifest] = []
        for i in range(0, len(requests), shard_size):
            shard = requests[i : i + shard_size]
            manifest = self._submit_shard(
                model_slug=model_slug,
                model_alias=model_alias,
                stage=stage,
                dataset=dataset,
                requests=shard,
                endpoint=endpoint,
                shard_index=i // shard_size,
            )
            manifests.append(manifest)
        return manifests

    def _submit_shard(
        self,
        *,
        model_slug: str,
        model_alias: str,
        stage: str,
        dataset: str,
        requests: list[BatchRequest],
        endpoint: str,
        shard_index: int,
    ) -> BatchManifest:
        manifest_id = f"{stage}_{dataset}_{model_alias}_{shard_index}_{uuid4().hex[:8]}"
        manifest = BatchManifest(
            manifest_id=manifest_id,
            run_id=run_id(),
            stage=stage,
            dataset=dataset,
            model_slug=model_slug,
            model_alias=model_alias,
            custom_ids=[r.custom_id for r in requests],
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        batch_requests = []
        for req in requests:
            body: dict[str, Any] = {
                "model": model_slug,
                "messages": req.messages,
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            }
            if req.response_schema is not None:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "dajury_response",
                        "strict": True,
                        "schema": req.response_schema,
                    },
                }
            batch_requests.append({"custom_id": req.custom_id, "body": body})
            self._append_ledger(
                custom_id=req.custom_id,
                stage=stage,
                dataset=dataset,
                model_alias=model_alias,
                model_slug=model_slug,
                request=body,
                metadata=req.metadata,
            )

        created = self.client.submit_batch(
            endpoint=endpoint,
            model=model_slug,
            requests=batch_requests,
        )
        manifest.batch_id = created.get("id")
        manifest.status = created.get("status", "SUBMITTED").upper()
        manifest_path = self.manifests_dir / f"{manifest_id}.json"
        manifest.manifest_path = str(manifest_path)
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest

    def poll(self, manifest: BatchManifest, interval: float = 30.0) -> BatchManifest:
        if not manifest.batch_id:
            raise ValueError("Manifest has no batch_id")
        batch = self.client.poll_batch(manifest.batch_id, interval=interval)
        manifest.status = batch.get("status", manifest.status).upper()
        if manifest.manifest_path:
            Path(manifest.manifest_path).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest

    def collect(self, manifest: BatchManifest) -> list[BatchResult]:
        if not manifest.batch_id:
            raise ValueError("Manifest has no batch_id")
        batch = self.client.get_batch(manifest.batch_id)
        manifest.status = batch.get("status", manifest.status).upper()
        results: list[BatchResult] = []
        raw_path = self.raw_dir / f"{manifest.manifest_id}.json"
        raw_path.write_text(json.dumps(batch, indent=2), encoding="utf-8")

        for item in batch.get("results") or []:
            custom_id = item.get("custom_id", "")
            response = item.get("response") or {}
            status_code = response.get("status_code")
            body = response.get("body") or {}
            result = BatchResult(custom_id=custom_id, status_code=status_code)
            if status_code == 200 and body:
                try:
                    content = extract_message_content(body)
                    result.content = content
                    result.parsed = parse_json_content(content)
                    result.parse_status = "ok"
                    usage = extract_usage(body)
                    result.input_tokens = usage.get("input_tokens")
                    result.output_tokens = usage.get("output_tokens")
                    result.usage_cost = usage.get("usage_cost")
                    result.model = body.get("model")
                except Exception as exc:  # noqa: BLE001
                    result.error = str(exc)
                    result.parse_status = "invalid_json"
            else:
                error = response.get("error") or item.get("error")
                result.error = json.dumps(error) if error else "unknown_error"
                result.parse_status = "failed"
            results.append(result)
            self._update_ledger(result)

        if manifest.status == "COMPLETED":
            manifest.completed_at = datetime.now(timezone.utc).isoformat()
        if manifest.manifest_path:
            Path(manifest.manifest_path).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return results

    def requeue_failed(self, results: list[BatchResult], original_requests: dict[str, BatchRequest], **kwargs: Any) -> list[BatchManifest]:
        failed_ids = {r.custom_id for r in results if r.parse_status != "ok"}
        if not failed_ids:
            return []
        retry_requests = [original_requests[cid] for cid in failed_ids if cid in original_requests]
        if not retry_requests:
            return []
        return self.submit(requests=retry_requests, **kwargs)

    def _append_ledger(
        self,
        *,
        custom_id: str,
        stage: str,
        dataset: str,
        model_alias: str,
        model_slug: str,
        request: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        record = {
            "custom_id": custom_id,
            "run_id": run_id(),
            "stage": stage,
            "dataset": dataset,
            "model_alias": model_alias,
            "model_slug": model_slug,
            "request_sha256": sha256_hex(canonical_json(request)),
            "status": "submitted",
            **metadata,
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _update_ledger(self, result: BatchResult) -> None:
        if not self.ledger_path.exists():
            return
        lines = self.ledger_path.read_text(encoding="utf-8").splitlines()
        updated = False
        for i, line in enumerate(lines):
            record = json.loads(line)
            if record.get("custom_id") == result.custom_id:
                record.update(
                    {
                        "status": "completed" if result.parse_status == "ok" else "failed",
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "usage_cost": result.usage_cost,
                        "parse_status": result.parse_status,
                    }
                )
                lines[i] = json.dumps(record)
                updated = True
                break
        if updated:
            self.ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
