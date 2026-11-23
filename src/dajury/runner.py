from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from dajury.config import (
    get_experiment_config,
    get_models_config,
    get_task_config,
    output_dir,
    prompt_hash,
    results_dir,
)
from dajury.data.edos import read_jsonl, write_jsonl
from dajury.eval.costs import pricing_snapshot
from dajury.io_utils import load_prediction_rows, write_jsonl_predictions
from dajury.eval.metrics import normalized_primary, primary_score
from dajury.openrouter.batch_runner import BatchRunner
from dajury.openrouter.concurrent_sync import ConcurrentSyncRunner
from dajury.pipeline.adjudicate import build_chair_request
from dajury.pipeline.aggregate import (
    aggregate_views,
    argmax_label,
    compute_reliability,
    compute_weights,
    weighted_prediction,
)
from dajury.pipeline.augment import build_augment_request
from dajury.pipeline.baseline import heterogeneous_soft_vote, self_consistency_aggregate
from dajury.pipeline.juror import build_juror_request, normalize_probabilities
from dajury.pipeline.uncertainty import composite_uncertainty
from dajury.pipeline.validate import (
    VALIDATOR_PROMPT_VERSION,
    VALIDATOR_STAGE,
    build_validate_request,
    compute_acceptance,
)
from dajury.types import BatchRequest, BatchResult, Example


JURORS = ("lite", "luna", "haiku")


class ExperimentRunner:
    def __init__(self, split: str = "test", mode: str = "auto") -> None:
        self.split = split
        self.mode = mode
        self.cfg = get_experiment_config()
        self.models = get_models_config()
        self.batch_runner = BatchRunner()
        self.sync_runner = ConcurrentSyncRunner(max_workers=6)
        self.parsed_dir = output_dir() / "parsed"
        self.views_dir = output_dir() / "views"
        self.predictions_dir = output_dir() / "predictions"
        for d in (self.parsed_dir, self.views_dir, self.predictions_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._request_map: dict[str, BatchRequest] = {}

    def _prediction_stem(self, name: str, dataset: str) -> Path:
        """Pilot writes sidecars so test prediction files are never overwritten."""
        if self.split == "pilot":
            return self.predictions_dir / f"{name}_{dataset}_pilot.jsonl"
        return self.predictions_dir / f"{name}_{dataset}.jsonl"

    def _examples(self, dataset: str) -> list[Example]:
        if self.split == "pilot":
            all_pilot = read_jsonl(Path(__import__("dajury.config", fromlist=["data_dir"]).data_dir()) / "pilot.jsonl")
            return [e for e in all_pilot if e.dataset == dataset]
        return read_jsonl(Path(__import__("dajury.config", fromlist=["data_dir"]).data_dir()) / dataset / f"{self.split}.jsonl")

    def _save_parsed(self, stage: str, dataset: str, results: list[BatchResult]) -> None:
        path = self.parsed_dir / f"{stage}_{dataset}_{self.split}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r.model_dump()) + "\n")

    def _load_parsed_map(self, stage: str, dataset: str) -> dict[str, BatchResult]:
        path = self.parsed_dir / f"{stage}_{dataset}_{self.split}.jsonl"
        out: dict[str, BatchResult] = {}
        if not path.exists():
            return out
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = BatchResult.model_validate_json(line)
                    out[r.custom_id] = r
        return out

    def _submit_and_collect(
        self,
        *,
        stage: str,
        dataset: str,
        requests: list[BatchRequest],
        model_alias: str,
    ) -> list[BatchResult]:
        if not requests:
            return []
        for req in requests:
            self._request_map[req.custom_id] = req
            req.metadata.setdefault("stage", stage)
            req.metadata.setdefault("dataset", dataset)
            req.metadata.setdefault("model_alias", model_alias)
        model_slug = self.models[model_alias]["batch_slug"]
        sync_slug = self.models[model_alias]["sync_slug"]

        use_sync = self.mode == "sync"
        if self.mode == "auto":
            # Batch queues can take hours; use sync for pilot-sized runs.
            use_sync = len(requests) <= 2500

        if use_sync:
            all_results = self.sync_runner.run_many(sync_slug, requests)
            self._save_parsed(stage, dataset, all_results)
            return all_results

        manifests = self.batch_runner.submit(
            model_slug=model_slug,
            model_alias=model_alias,
            stage=stage,
            dataset=dataset,
            requests=requests,
            shard_size=self.cfg.batch["max_requests_per_batch"],
        )
        all_results: list[BatchResult] = []
        for manifest in manifests:
            self.batch_runner.poll(manifest, interval=self.cfg.batch["poll_interval_seconds"])
            results = self.batch_runner.collect(manifest)
            all_results.extend(results)
            failed = [r for r in results if r.parse_status != "ok"]
            requeues = 0
            while failed and requeues < self.cfg.batch["max_requeues"]:
                retry_manifests = self.batch_runner.requeue_failed(
                    failed,
                    self._request_map,
                    model_slug=model_slug,
                    model_alias=model_alias,
                    stage=stage,
                    dataset=dataset,
                    shard_size=self.cfg.batch["max_requests_per_batch"],
                )
                failed = []
                for rm in retry_manifests:
                    self.batch_runner.poll(rm, interval=self.cfg.batch["poll_interval_seconds"])
                    retry_results = self.batch_runner.collect(rm)
                    all_results.extend(retry_results)
                    failed.extend([r for r in retry_results if r.parse_status != "ok"])
                requeues += 1
        self._save_parsed(stage, dataset, all_results)
        return all_results

    def run_augment(self, dataset: str) -> None:
        examples = self._examples(dataset)
        requests = [build_augment_request(ex) for ex in examples]
        self._submit_and_collect(stage="augment", dataset=dataset, requests=requests, model_alias="luna")

    def _validator_thresholds(self) -> dict[str, float]:
        freeze_path = results_dir() / "08_provenance" / "validator_freeze.json"
        if self.split == "test" and freeze_path.exists():
            return dict(json.loads(freeze_path.read_text(encoding="utf-8"))["thresholds"])
        return dict(self.cfg.thresholds)

    def run_validate(self, dataset: str) -> list[BatchResult]:
        """Gemini view validation over cached Luna augmentations."""
        examples = self._examples(dataset)
        augment_map = self._load_parsed_map("augment", dataset)
        existing = self._load_parsed_map(VALIDATOR_STAGE, dataset)
        have_ex_ids = {
            cid.split("|")[3]
            for cid, r in existing.items()
            if r.parse_status in {"ok", "repaired"} and r.parsed
        }
        ex_by_id = {ex.example_id: ex for ex in examples}
        requests: list[BatchRequest] = []
        views_store: dict[str, Any] = {}
        for cid, result in augment_map.items():
            if result.parse_status != "ok" or not result.parsed:
                continue
            ex_id = cid.split("|")[3]
            ex = ex_by_id.get(ex_id)
            if not ex:
                continue
            views_store[ex_id] = result.parsed
            req = build_validate_request(ex, result.parsed)
            if ex_id in have_ex_ids:
                continue
            requests.append(req)
        views_path = self.views_dir / f"generated_{dataset}_{self.split}.json"
        views_path.write_text(json.dumps(views_store, indent=2), encoding="utf-8")
        print(
            f"[validate] {dataset}/{self.split}: {len(requests)} new Gemini audits "
            f"(skip {len(have_ex_ids)} cached)",
            flush=True,
        )
        if requests:
            self._submit_and_collect(
                stage=VALIDATOR_STAGE,
                dataset=dataset,
                requests=requests,
                model_alias="gemini",
            )
        self._build_accepted_views(
            dataset,
            validate_stage=VALIDATOR_STAGE,
            thresholds=self._validator_thresholds(),
        )
        return list(self._load_parsed_map(VALIDATOR_STAGE, dataset).values())

    def _thresholds_with_mean(self, mean: float | None = None) -> dict[str, float]:
        thresholds = dict(self.cfg.thresholds)
        if mean is not None:
            thresholds["validator_mean"] = float(mean)
        return thresholds

    def _build_accepted_views(
        self,
        dataset: str,
        *,
        validate_stage: str,
        thresholds: dict[str, float],
        out_suffix: str = "",
    ) -> dict[str, Any]:
        examples = self._examples(dataset)
        ex_by_id = {ex.example_id: ex for ex in examples}
        augment_map = self._load_parsed_map("augment", dataset)
        validate_map = self._load_parsed_map(validate_stage, dataset)
        aug_by_id: dict[str, dict[str, Any]] = {}
        for cid, result in augment_map.items():
            if result.parse_status in {"ok", "repaired"} and result.parsed:
                aug_by_id[cid.split("|")[3]] = result.parsed
        accepted_views: dict[str, dict[str, Any]] = {}
        n_lit = n_prag = n = 0
        for cid, result in validate_map.items():
            if result.parse_status not in {"ok", "repaired"} or not result.parsed:
                continue
            ex_id = cid.split("|")[3]
            ex = ex_by_id.get(ex_id)
            aug = aug_by_id.get(ex_id)
            if not ex or not aug:
                continue
            n += 1
            accepted: dict[str, Any] = {"original": ex.text}
            for key, short in (
                ("literal_normalization", "literal"),
                ("pragmatic_gloss", "pragmatic"),
            ):
                scores = result.parsed.get(key, {}).get("scores", {})
                if not scores:
                    continue
                overall, ok = compute_acceptance(scores, thresholds)
                if ok:
                    accepted[short] = {
                        "text": aug.get(key, {}).get("text", ""),
                        "weight": overall,
                        "scores": scores,
                    }
                    if short == "literal":
                        n_lit += 1
                    else:
                        n_prag += 1
            accepted_views[ex_id] = accepted
        out_name = f"accepted_{dataset}_{self.split}{out_suffix}.json"
        (self.views_dir / out_name).write_text(json.dumps(accepted_views, indent=2), encoding="utf-8")
        rates = {
            "n": n,
            "literal_accept_rate": (n_lit / n) if n else 0.0,
            "pragmatic_accept_rate": (n_prag / n) if n else 0.0,
            "literal_accepted": n_lit,
            "pragmatic_accepted": n_prag,
        }
        print(
            f"[accepted{out_suffix}] {dataset}/{self.split}: "
            f"literal={rates['literal_accept_rate']:.3f} pragmatic={rates['pragmatic_accept_rate']:.3f} n={n}",
            flush=True,
        )
        return {"accepted_views": accepted_views, "rates": rates}

    def _score_histograms(self, dataset: str, validate_stage: str) -> dict[str, Any]:
        validate_map = self._load_parsed_map(validate_stage, dataset)
        means: dict[str, list[float]] = {"literal": [], "pragmatic": []}
        for result in validate_map.values():
            if result.parse_status not in {"ok", "repaired"} or not result.parsed:
                continue
            for key, short in (("literal_normalization", "literal"), ("pragmatic_gloss", "pragmatic")):
                scores = result.parsed.get(key, {}).get("scores", {})
                if not scores:
                    continue
                overall, _ = compute_acceptance(scores, self.cfg.thresholds)
                means[short].append(overall)
        out: dict[str, Any] = {}
        for short, vals in means.items():
            if not vals:
                out[short] = {"n": 0}
                continue
            vals_sorted = sorted(vals)
            out[short] = {
                "n": len(vals),
                "mean": sum(vals) / len(vals),
                "p10": vals_sorted[max(0, int(0.1 * (len(vals_sorted) - 1)))],
                "p50": vals_sorted[len(vals_sorted) // 2],
                "p90": vals_sorted[min(len(vals_sorted) - 1, int(0.9 * (len(vals_sorted) - 1)))],
                "frac_ge_0.80": sum(1 for v in vals if v >= 0.80) / len(vals),
                "frac_ge_0.90": sum(1 for v in vals if v >= 0.90) / len(vals),
            }
        return out

    def freeze_validator_on_pilot(self) -> dict[str, Any]:
        """Run Gemini validation on pilot; lock accept rule without using test labels."""
        assert self.split == "pilot"
        datasets = ("edos_a", "tweeteval_irony")
        for dataset in datasets:
            self.run_validate(dataset)

        candidate_means = (0.80, 0.85, 0.90)
        candidates: list[dict[str, Any]] = []
        for mean in candidate_means:
            thresholds = self._thresholds_with_mean(mean)
            rates_by_ds: dict[str, dict[str, float]] = {}
            avg_accept = []
            for dataset in datasets:
                built = self._build_accepted_views(
                    dataset,
                    validate_stage=VALIDATOR_STAGE,
                    thresholds=thresholds,
                    out_suffix=f"_mean{mean:.2f}",
                )
                rates_by_ds[dataset] = built["rates"]
                avg_accept.append(
                    0.5 * (built["rates"]["literal_accept_rate"] + built["rates"]["pragmatic_accept_rate"])
                )
            candidates.append(
                {
                    "validator_mean": mean,
                    "rates": rates_by_ds,
                    "avg_accept": sum(avg_accept) / len(avg_accept),
                }
            )

        viable = [c for c in candidates if 0.40 < c["avg_accept"] <= 0.98]
        if viable:
            best = min(viable, key=lambda c: c["avg_accept"])
        else:
            above = [c for c in candidates if c["avg_accept"] > 0.98]
            if above:
                best = max(candidates, key=lambda c: c["validator_mean"])
            else:
                below = [c for c in candidates if c["avg_accept"] <= 0.40]
                best = max(below, key=lambda c: c["avg_accept"]) if below else candidates[0]

        thresholds = self._thresholds_with_mean(best["validator_mean"])
        histograms = {ds: self._score_histograms(ds, VALIDATOR_STAGE) for ds in datasets}
        for dataset in datasets:
            self._build_accepted_views(
                dataset,
                validate_stage=VALIDATOR_STAGE,
                thresholds=thresholds,
            )
            # Drop pilot threshold probe files.
            for mean in candidate_means:
                probe = self.views_dir / f"accepted_{dataset}_{self.split}_mean{mean:.2f}.json"
                if probe.exists():
                    probe.unlink()

        freeze = {
            "prompt": "validator.txt",
            "prompt_version": VALIDATOR_PROMPT_VERSION,
            "prompt_sha256": prompt_hash("validator.txt"),
            "model_alias": "gemini",
            "model_slug": "google/gemini-3.7-flash",
            "stage": VALIDATOR_STAGE,
            "thresholds": {
                "validator_mean": thresholds["validator_mean"],
                "validator_referent": thresholds["validator_referent"],
                "validator_polarity": thresholds["validator_polarity"],
                "validator_no_new_facts": thresholds["validator_no_new_facts"],
            },
            "candidates": candidates,
            "selected": best,
            "histograms": histograms,
            "selection_rule": (
                "prefer avg accept in (0.40, 0.98]; among viable pick lowest avg accept "
                "(stricter); no test labels used"
            ),
            "rubber_stamp_warning": best["avg_accept"] > 0.98,
        }
        prov = results_dir() / "08_provenance"
        prov.mkdir(parents=True, exist_ok=True)
        (prov / "validator_freeze.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
        (results_dir() / "00_pilot").mkdir(parents=True, exist_ok=True)
        (results_dir() / "00_pilot" / "validator_freeze.json").write_text(
            json.dumps(freeze, indent=2), encoding="utf-8"
        )
        print(
            f"[validator freeze] mean={best['validator_mean']:.2f} "
            f"avg_accept={best['avg_accept']:.3f} rubber_stamp={freeze['rubber_stamp_warning']}",
            flush=True,
        )
        return freeze

    def _fill_missing_juror_views(self, dataset: str, accepted_views: dict[str, dict[str, Any]]) -> int:
        """Only request juror calls for views Gemini newly accepted that lack cached juror outputs."""
        examples = self._examples(dataset)
        ex_by_id = {ex.example_id: ex for ex in examples}
        n_extra = 0
        for alias in JURORS:
            juror_map = self._load_parsed_map(f"juror_{alias}", dataset)
            have: set[tuple[str, str]] = set()
            for cid, result in juror_map.items():
                if result.parse_status in {"ok", "repaired"}:
                    parts = cid.split("|")
                    have.add((parts[3], parts[5]))
            requests: list[BatchRequest] = []
            for ex_id, views in accepted_views.items():
                ex = ex_by_id.get(ex_id)
                if not ex:
                    continue
                for short in ("literal", "pragmatic"):
                    if short not in views:
                        continue
                    if (ex_id, short) in have:
                        continue
                    requests.append(
                        build_juror_request(
                            ex,
                            model_alias=alias,
                            view=short,
                            view_text=views[short]["text"],
                        )
                    )
            if requests:
                print(f"[validate jurors] {dataset}/{alias}: {len(requests)} new view calls", flush=True)
                self._submit_and_collect(
                    stage=f"juror_{alias}",
                    dataset=dataset,
                    requests=requests,
                    model_alias=alias,
                )
                n_extra += len(requests)
        return n_extra

    def run_jurors(self, dataset: str) -> None:
        examples = self._examples(dataset)
        accepted_path = self.views_dir / f"accepted_{dataset}_{self.split}.json"
        if not accepted_path.exists():
            self._build_accepted_views(
                dataset,
                validate_stage=VALIDATOR_STAGE,
                thresholds=self._validator_thresholds(),
            )
        accepted_views = json.loads(accepted_path.read_text(encoding="utf-8"))
        self._fill_missing_juror_views(dataset, accepted_views)
        for model_alias in JURORS:
            requests: list[BatchRequest] = []
            for ex in examples:
                views = accepted_views.get(ex.example_id, {"original": ex.text})
                requests.append(build_juror_request(ex, model_alias=model_alias, view="original", view_text=ex.text))
                if "literal" in views:
                    requests.append(
                        build_juror_request(
                            ex, model_alias=model_alias, view="literal",
                            view_text=views["literal"]["text"],
                        )
                    )
                if "pragmatic" in views:
                    requests.append(
                        build_juror_request(
                            ex, model_alias=model_alias, view="pragmatic",
                            view_text=views["pragmatic"]["text"],
                        )
                    )
            self._submit_and_collect(stage=f"juror_{model_alias}", dataset=dataset, requests=requests, model_alias=model_alias)

    def run_baselines(self, dataset: str) -> None:
        task = get_task_config(dataset)
        examples = self._examples(dataset)
        ex_by_id = {ex.example_id: ex for ex in examples}
        juror_maps = {alias: self._load_parsed_map(f"juror_{alias}", dataset) for alias in JURORS}
        baseline_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        original_probs: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
        for alias in JURORS:
            for cid, result in juror_maps[alias].items():
                parts = cid.split("|")
                if parts[5] != "original":
                    continue
                ex_id = parts[3]
                ex = ex_by_id.get(ex_id)
                if not ex or result.parse_status != "ok" or not result.parsed:
                    continue
                probs = normalize_probabilities(result.parsed, task.labels)
                original_probs[ex_id][alias] = probs
                baseline_rows[f"baseline_{alias}"].append(
                    self._prediction_record(ex, probs, method=f"B{JURORS.index(alias)+1}_{alias}")
                )
        hetero_rows = []
        for ex_id, probs_map in original_probs.items():
            ex = ex_by_id[ex_id]
            soft = heterogeneous_soft_vote(probs_map, task.labels)
            hetero_rows.append(self._prediction_record(ex, soft, method="B5_hetero"))
        for alias, rows in baseline_rows.items():
            write_jsonl_predictions(rows, self.predictions_dir / f"{alias}_{dataset}.jsonl")
        write_jsonl_predictions(hetero_rows, self.predictions_dir / f"hetero_soft_{dataset}.jsonl")

    def run_self_consistency(self, dataset: str, model_alias: str) -> None:
        task = get_task_config(dataset)
        examples = self._examples(dataset)
        requests = []
        for ex in examples:
            for rep in range(self.cfg.self_consistency["n_samples"]):
                requests.append(
                    build_juror_request(
                        ex,
                        model_alias=model_alias,
                        view="original",
                        view_text=ex.text,
                        rep=rep,
                        stage="selfcon",
                        temperature=self.cfg.temperatures["self_consistency"],
                    )
                )
        results = self._submit_and_collect(stage="selfcon", dataset=dataset, requests=requests, model_alias=model_alias)
        by_example: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in results:
            if r.parse_status == "ok" and r.parsed:
                ex_id = r.custom_id.split("|")[3]
                by_example[ex_id].append(r.parsed)
        rows = []
        ex_by_id = {ex.example_id: ex for ex in examples}
        for ex_id, samples in by_example.items():
            ex = ex_by_id[ex_id]
            agg = self_consistency_aggregate(samples, task.labels)
            rows.append(self._prediction_record(ex, agg["probabilities"], method="B4_self_consistency", extra=agg))
        write_jsonl_predictions(rows, self.predictions_dir / f"self_consistency_{dataset}.jsonl")

    def aggregate_da_jury(self, dataset: str) -> None:
        task = get_task_config(dataset)
        examples = self._examples(dataset)
        ex_by_id = {ex.example_id: ex for ex in examples}
        accepted_path = self.views_dir / f"accepted_{dataset}_{self.split}.json"
        accepted_views = json.loads(accepted_path.read_text(encoding="utf-8")) if accepted_path.exists() else {}
        juror_maps = {alias: self._load_parsed_map(f"juror_{alias}", dataset) for alias in JURORS}
        base_rows = []
        for ex in examples:
            juror_distributions: dict[str, dict[str, float]] = {}
            reliabilities: dict[str, float] = {}
            d_values: dict[str, float] = {}
            for alias in JURORS:
                view_items: list[tuple[float, dict[str, float]]] = []
                original_probs = None
                aux_views: list[tuple[float, dict[str, float]]] = []
                for cid, result in juror_maps[alias].items():
                    if result.parse_status != "ok" or not result.parsed:
                        continue
                    parts = cid.split("|")
                    if parts[3] != ex.example_id:
                        continue
                    view = parts[5]
                    probs = normalize_probabilities(result.parsed, task.labels)
                    if view == "original":
                        original_probs = probs
                        view_items.append((1.0, probs))
                    elif view == "literal":
                        weight = accepted_views.get(ex.example_id, {}).get("literal", {}).get("weight", 0.0)
                        if weight > 0:
                            view_items.append((weight, probs))
                            aux_views.append((weight, probs))
                    elif view == "pragmatic":
                        weight = accepted_views.get(ex.example_id, {}).get("pragmatic", {}).get("weight", 0.0)
                        if weight > 0:
                            view_items.append((weight, probs))
                            aux_views.append((weight, probs))
                if original_probs is None:
                    continue
                q_j = aggregate_views(view_items, task.labels)
                r_j, d_j = compute_reliability(original_probs, aux_views, task.labels)
                juror_distributions[alias] = q_j
                reliabilities[alias] = r_j if aux_views else 0.0
                d_values[alias] = d_j
            if not juror_distributions:
                continue
            if all(r == 0.0 for r in reliabilities.values()):
                weights = {k: 1.0 / len(juror_distributions) for k in juror_distributions}
            else:
                weights = compute_weights(reliabilities, self.cfg.thresholds["epsilon"])
            p_base = weighted_prediction(juror_distributions, weights, task.labels)
            uncertainty = composite_uncertainty(p_base, juror_distributions, d_values, task.labels)
            base_rows.append(
                self._prediction_record(
                    ex,
                    p_base,
                    method="M1_da_base",
                    extra={
                        "juror_distributions": juror_distributions,
                        "weights": weights,
                        "reliabilities": reliabilities,
                        "d_values": d_values,
                        "uncertainty": uncertainty,
                    },
                )
            )
        write_jsonl_predictions(base_rows, self._prediction_stem("da_base", dataset))

    def run_chair(self, dataset: str) -> None:
        task = get_task_config(dataset)
        base_rows = load_prediction_rows(self._prediction_stem("da_base", dataset))
        fraction = self.cfg.thresholds["chair_top_fraction"]
        sorted_rows = sorted(base_rows, key=lambda r: r.get("uncertainty", {}).get("U", 0.0), reverse=True)
        n_chair = max(1, int(round(len(sorted_rows) * fraction)))
        selected = {r["example_id"] for r in sorted_rows[:n_chair]}
        selection_path = self._prediction_stem("chair_selection", dataset)
        selection_path.write_text("\n".join(json.dumps(r) for r in sorted_rows[:n_chair]) + "\n", encoding="utf-8")
        examples = self._examples(dataset)
        ex_by_id = {ex.example_id: ex for ex in examples}
        base_by_id = {r["example_id"]: r for r in base_rows}
        chair_probs = self._chair_probs_from_results(
            list(self._load_parsed_map("chair", dataset).values()),
            task.labels,
        )
        need = selected - set(chair_probs.keys())
        requests = []
        for ex_id in sorted(need):
            ex = ex_by_id.get(ex_id)
            base = base_by_id.get(ex_id)
            if not ex or not base:
                continue
            payload = {
                "accepted_views": base.get("accepted_views", []),
                "jury_records": [
                    {
                        "label": argmax_label(probs),
                        "probabilities": probs,
                        "reliability": base.get("reliabilities", {}).get(alias, 0.0),
                        "evidence_spans": [],
                    }
                    for alias, probs in base.get("juror_distributions", {}).items()
                ],
            }
            requests.append(build_chair_request(ex, payload))
        if requests:
            print(
                f"[chair] {dataset}: selected={len(selected)} "
                f"reuse={len(selected) - len(requests)} new={len(requests)}",
                flush=True,
            )
            new_results = self._submit_and_collect(
                stage="chair", dataset=dataset, requests=requests, model_alias="gemini",
            )
            chair_probs.update(self._chair_probs_from_results(new_results, task.labels))
        full_rows = []
        for row in base_rows:
            ex_id = row["example_id"]
            if ex_id in selected and ex_id in chair_probs:
                probs = chair_probs[ex_id]
                full_rows.append(
                    {
                        **row,
                        "method": "M2_da_full",
                        "predicted_label": argmax_label(probs),
                        "probabilities": probs,
                        "chair_used": True,
                    }
                )
            else:
                full_rows.append({**row, "method": "M2_da_full", "chair_used": False})
        write_jsonl_predictions(full_rows, self._prediction_stem("da_full", dataset))

    def _chair_probs_from_results(
        self,
        chair_results: list[BatchResult],
        labels: list[str],
    ) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for result in chair_results:
            if result.parse_status not in {"ok", "repaired"} or not result.parsed:
                continue
            ex_id = result.custom_id.split("|")[3]
            parsed = result.parsed
            out[ex_id] = normalize_probabilities(
                {
                    "label": parsed.get("final_label"),
                    "probabilities": parsed.get("probabilities", {}),
                },
                labels,
            )
        return out

    def derive_ablations(self, dataset: str) -> None:
        task = get_task_config(dataset)
        base_rows = load_prediction_rows(self.predictions_dir / f"da_base_{dataset}.jsonl")
        full_rows = load_prediction_rows(self.predictions_dir / f"da_full_{dataset}.jsonl")
        hetero_rows = load_prediction_rows(self.predictions_dir / f"hetero_soft_{dataset}.jsonl")
        hetero_by_id = {r["example_id"]: r for r in hetero_rows}
        a1, a2, a3 = [], [], []
        for row in base_rows:
            ex_id = row["example_id"]
            if ex_id in hetero_by_id:
                a1.append({**hetero_by_id[ex_id], "method": "A1_no_views"})
            juror_distributions = row.get("juror_distributions", {})
            if juror_distributions:
                equal_w = {k: 1.0 / len(juror_distributions) for k in juror_distributions}
                probs = weighted_prediction(juror_distributions, equal_w, task.labels)
                a2.append(self._prediction_record_from_row(row, probs, "A2_equal_weights", row))
            a3.append({**row, "method": "A3_no_chair"})
        write_jsonl_predictions(a1, self.predictions_dir / f"ablation_no_views_{dataset}.jsonl")
        write_jsonl_predictions(a2, self.predictions_dir / f"ablation_equal_weights_{dataset}.jsonl")
        write_jsonl_predictions(a3, self.predictions_dir / f"ablation_no_chair_{dataset}.jsonl")

    def _prediction_record(
        self,
        ex: Example,
        probs: dict[str, float],
        method: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec = {
            "example_id": ex.example_id,
            "dataset": ex.dataset,
            "split": ex.split,
            "gold_label": ex.gold_label,
            "predicted_label": argmax_label(probs),
            "probabilities": probs,
            "method": method,
        }
        if extra:
            rec.update(extra)
        return rec

    def _prediction_record_from_row(self, ex_row: dict[str, Any], probs: dict[str, float], method: str, source: dict[str, Any]) -> dict[str, Any]:
        return {
            **ex_row,
            "predicted_label": argmax_label(probs),
            "probabilities": probs,
            "method": method,
            "uncertainty": source.get("uncertainty", {}),
            "juror_distributions": source.get("juror_distributions", {}),
            "weights": source.get("weights", {}),
            "reliabilities": source.get("reliabilities", {}),
        }


def choose_self_consistency_model() -> str:
    pred_dir = output_dir() / "predictions"
    scores: dict[str, list[float]] = defaultdict(list)
    for alias in JURORS:
        for dataset in ("edos_a", "tweeteval_irony"):
            path = pred_dir / f"baseline_{alias}_{dataset}.jsonl"
            if not path.exists():
                continue
            rows = load_prediction_rows(path)
            y_true = [r["gold_label"] for r in rows]
            y_pred = [r["predicted_label"] for r in rows]
            scores[alias].append(normalized_primary(primary_score(y_true, y_pred, dataset), dataset))
    best = max(scores.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[0]
    return best


def write_pilot_report() -> None:
    from dajury.eval.export import evaluate_method

    pilot_dir = results_dir() / "00_pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"prompt_hashes": {
        "augmentor_v1.txt": prompt_hash("augmentor_v1.txt"),
        "validator.txt": prompt_hash("validator.txt"),
        "juror_v1.txt": prompt_hash("juror_v1.txt"),
        "chair_v1.txt": prompt_hash("chair_v1.txt"),
    }}
    for dataset in ("edos_a", "tweeteval_irony"):
        for method_file in ("da_base", "hetero_soft", "da_full"):
            path = output_dir() / "predictions" / f"{method_file}_{dataset}_pilot.jsonl"
            if path.exists():
                report[f"{method_file}_{dataset}"] = evaluate_method(load_prediction_rows(path), dataset)
    (pilot_dir / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    prov = results_dir() / "08_provenance"
    prov.mkdir(parents=True, exist_ok=True)
    (prov / "pricing_snapshot.json").write_text(json.dumps(pricing_snapshot(), indent=2), encoding="utf-8")
    (prov / "prompt_hashes.json").write_text(json.dumps(report["prompt_hashes"], indent=2), encoding="utf-8")
