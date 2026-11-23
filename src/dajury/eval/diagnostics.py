from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from dajury.config import data_dir, output_dir, results_dir
from dajury.io_utils import load_prediction_rows


def export_diagnostics() -> dict:
    views_dir = output_dir() / "views"
    pred_dir = output_dir() / "predictions"
    out_dir = results_dir() / "06_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    for dataset in ("edos_a", "tweeteval_irony"):
        accepted_path = views_dir / f"accepted_{dataset}_test.json"
        if not accepted_path.exists():
            accepted_path = views_dir / f"accepted_{dataset}_pilot.json"
        if accepted_path.exists():
            accepted = json.loads(accepted_path.read_text(encoding="utf-8"))
            n = len(accepted)
            lit = sum(1 for v in accepted.values() if "literal" in v)
            prag = sum(1 for v in accepted.values() if "pragmatic" in v)
            summary[dataset] = {
                "n_examples": n,
                "literal_accept_rate": lit / n if n else 0,
                "pragmatic_accept_rate": prag / n if n else 0,
            }

        base_path = pred_dir / f"da_base_{dataset}.jsonl"
        hetero_path = pred_dir / f"hetero_soft_{dataset}.jsonl"
        if base_path.exists() and hetero_path.exists():
            base = load_prediction_rows(base_path)
            hetero = load_prediction_rows(hetero_path)
            hetero_by_id = {r["example_id"]: r for r in hetero}
            rescues = regressions = 0
            for row in base:
                ex_id = row["example_id"]
                gold = row.get("gold_label")
                if not gold or ex_id not in hetero_by_id:
                    continue
                h_pred = hetero_by_id[ex_id]["predicted_label"]
                b_pred = row["predicted_label"]
                h_wrong = h_pred != gold
                b_wrong = b_pred != gold
                if h_wrong and not b_wrong:
                    rescues += 1
                if not h_wrong and b_wrong:
                    regressions += 1
            summary.setdefault(dataset, {})["rescues_vs_hetero"] = rescues
            summary.setdefault(dataset, {})["regressions_vs_hetero"] = regressions

        rel_dir = results_dir() / "04_reliability"
        rel_dir.mkdir(parents=True, exist_ok=True)
        if base_path.exists():
            rows = load_prediction_rows(base_path)
            uncertainties = [r.get("uncertainty", {}) for r in rows]
            avg_u = sum(u.get("U", 0) for u in uncertainties) / max(len(uncertainties), 1)
            summary.setdefault(dataset, {})["mean_uncertainty"] = avg_u

        base_by_id = {r["example_id"]: r for r in load_prediction_rows(base_path)} if base_path.exists() else {}
        for method_key, fname in (("full", "da_full"),):
            path = pred_dir / f"{fname}_{dataset}.jsonl"
            if not path.exists() or not base_by_id:
                continue
            rescues = regressions = chair_n = 0
            for row in load_prediction_rows(path):
                if not row.get("chair_used"):
                    continue
                chair_n += 1
                gold = row.get("gold_label")
                base = base_by_id.get(row["example_id"])
                if not gold or not base:
                    continue
                b_ok = base["predicted_label"] == gold
                f_ok = row["predicted_label"] == gold
                if (not b_ok) and f_ok:
                    rescues += 1
                elif b_ok and (not f_ok):
                    regressions += 1
            summary.setdefault(dataset, {})[f"{method_key}_chair_n"] = chair_n
            summary.setdefault(dataset, {})[f"{method_key}_rescues_vs_base"] = rescues
            summary.setdefault(dataset, {})[f"{method_key}_regressions_vs_base"] = regressions

    (out_dir / "diagnostics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_provenance() -> None:
    out = results_dir() / "08_provenance"
    out.mkdir(parents=True, exist_ok=True)
    for dataset in ("edos_a", "tweeteval_irony"):
        src = data_dir() / dataset / "provenance.json"
        if src.exists():
            (out / f"{dataset}_provenance.json").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    manifests = list((output_dir() / "manifests").glob("*.json"))
    batch_ids = []
    for mpath in manifests:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        if data.get("batch_id"):
            batch_ids.append({"manifest": mpath.name, "batch_id": data["batch_id"], "status": data.get("status")})
    (out / "batch_manifest_index.json").write_text(json.dumps(batch_ids, indent=2), encoding="utf-8")
