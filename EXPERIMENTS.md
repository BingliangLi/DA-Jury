# Reproducing the DA-Jury experiments

This repository contains the code, prompts, and processed datasets used for the paper *DA-Jury: Diversity-Augmented LLM Juries with Semantic Stability Probes for Social Media Classification*.

The reported tables, confidence intervals, and per-example predictions are already in [`Experiment Results/`](Experiment%20Results/). You can inspect those without an API key. Rerunning model calls requires an [OpenRouter](https://openrouter.ai/) key in a local `.env` file, which is not part of this repository.

## What is included

| Path | Role |
| --- | --- |
| `data/` | Processed EDOS Task A and TweetEval Irony splits, plus the 240-example pilot |
| `configs/` | Models, task rubrics, seeds, temperatures, and routing fraction |
| `prompts/` `schemas/` | Augmentor, validator, juror, and chair instructions |
| `src/dajury/` | Inference pipeline, aggregation, uncertainty, and evaluation |
| `Experiment Results/` | Frozen pilot report, predictions, metrics, tests, and provenance |
| `scripts/` | Figure scripts for the paired-effect and risk–coverage plots |

`outputs/` is gitignored. It is created locally and holds the OpenRouter request cache, parsed responses, and ledgers. Do not commit it. `.env` is also gitignored.

## Processed datasets

The runner reads these JSONL files directly. Each row has `dataset`, `split`, `example_id`, `text`, `gold_label`, `gold_label_id`, and `source_metadata`.

| File | Examples | Use in the paper |
| --- | ---: | --- |
| `data/edos_a/test.jsonl` | 4,000 | EDOS Task A test, macro-F1 |
| `data/tweeteval_irony/test.jsonl` | 784 | TweetEval Irony test, irony-class F1 |
| `data/edos_a/dev.jsonl` | 2,000 | Development pool for the EDOS half of the pilot |
| `data/tweeteval_irony/dev.jsonl` | 955 | Development pool for the irony half of the pilot |
| `data/pilot.jsonl` | 240 | Balanced pilot: 60 per class from each dataset, seed 42 |
| `data/*/train.jsonl` | 14,000 / 2,862 | Prepared for completeness; the reported runs do not train on them |

SHA-256 checksums of the JSONL files are in `data/edos_a/provenance.json` and `data/tweeteval_irony/provenance.json`. Pilot ids are in `data/pilot_meta.json`.

These files were built from public Hugging Face copies of the official benchmarks:

- EDOS Task A: [`natural-lang-processing/sexismreddit`](https://huggingface.co/datasets/natural-lang-processing/sexismreddit)
- TweetEval Irony: [`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval), config `irony`

The text and labels remain subject to the original dataset terms. Cite Kirk et al. (SemEval 2023) and Barbieri et al. (Findings of EMNLP 2020) if you use them.

Rebuild only if you need to refresh from Hugging Face. That step needs `HF_TOKEN` when the source dataset requires authentication, and it overwrites the JSONL files in `data/`:

```bash
uv run dajury data prepare --dataset edos_a
uv run dajury data prepare --dataset tweeteval_irony
uv run dajury data pilot
```

## Setup

Python 3.11 or newer and [uv](https://github.com/astral-sh/uv).

```bash
uv sync
cp .env.example .env
```

Put your own key in `.env`. Leave the file untracked.

| Variable | Required for | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | any new model call | OpenRouter chat completions |
| `HF_TOKEN` | `dajury data prepare` only | Hugging Face download |
| `DAJURY_DATA_DIR` | no | default `./data` |
| `DAJURY_OUTPUT_DIR` | no | default `./outputs` |
| `DAJURY_RUN_ID` | no | default `main_v1` |

Local checks that do not call an API:

```bash
uv run pytest tests/test_core.py
```

## Reported configuration

Test evaluation uses the thresholds frozen on the pilot and stored in `Experiment Results/08_provenance/validator_freeze.json`:

- validator mean score at least 0.90
- referent, polarity, and no-new-facts scores each at least 0.70
- juror floor \(\varepsilon = 0.1\)
- chair on the highest-uncertainty 20% of each dataset
- uncertainty \(U = (U_H + U_J + U_V) / 3\)
- temperatures: augmentation 0.2, jurors and chair 0, self-consistency 0.7 with 3 samples
- prompts: augmentor, juror, and chair `p3`; validator `p5`

`configs/experiment.yaml` still lists a validator mean of 0.80 as the pre-freeze default. On the test split, the code loads `validator_freeze.json` when that file is present and uses 0.90.

Models, called through OpenRouter synchronous chat completions:

| Alias | Slug | Role |
| --- | --- | --- |
| Luna | `openai/gpt-5.6-luna` | semantic views and juror |
| Lite | `google/gemini-3.5-flash-lite` | juror |
| Haiku | `anthropic/claude-haiku-4.5` | juror and the reported self-consistency baseline |
| Gemini | `google/gemini-3.7-flash` | view validator and selective chair |

Submitted Batch API jobs did not finish. The numbers in `Experiment Results/` come from concurrent synchronous requests with an on-disk cache. See `Experiment Results/08_provenance/run_notes.json`.

## Reading the reported results

- `Experiment Results/02_metrics/main_table.csv` — primary scores
- `Experiment Results/03_statistics/` — paired bootstrap intervals and McNemar tests
- `Experiment Results/01_predictions/` — one JSONL file per method and dataset
- `Experiment Results/06_diagnostics/` — view acceptance, chair rescues, and EDOS Task B/C slices
- `Experiment Results/00_pilot/` — pilot report

Gold labels are used only when those files are scored. Routing during inference does not read them.

## Rerunning inference

A full uncached test run calls the APIs on all 4,784 test examples and costs on the order of the recorded ledger (about $61 in `Experiment Results/05_cost/`). Start with the pilot.

```bash
uv run dajury run all --split pilot --mode sync
uv run dajury run all --split test --mode sync
uv run dajury eval all
```

Individual stages use the same split and mode:

```bash
uv run dajury run stage --stage augment --split test --mode sync
uv run dajury run stage --stage validate --split test --mode sync
uv run dajury run stage --stage jurors --split test --mode sync
uv run dajury run stage --stage baselines --split test --mode sync
uv run dajury run stage --stage aggregate --split test --mode sync
uv run dajury run stage --stage chair --split test --mode sync
uv run dajury run stage --stage ablations --split test --mode sync
uv run dajury run stage --stage selfconsistency --split test --mode sync
```

`dajury eval all` reads `outputs/predictions/` and writes a new `Experiment Results/` export. Cached requests under `outputs/cache/` are reused when the model slug, prompt, schema, and temperature are unchanged.

Figures:

```bash
uv run python scripts/plot_paired_effects.py
uv run python scripts/plot_risk_coverage.py
```
