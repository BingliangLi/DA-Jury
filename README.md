# DA-Jury: Diversity-Augmented LLM Juries with Semantic Stability Probes for Social Media Classification

**Camera-ready paper for IEEE SSCI 2027.**  
**DA-Jury** = *Diversity-Augmented Jury*.

This repository contains the frozen experimental protocol, inference pipeline, and reported results for a **training-free** LLM jury that estimates *item-level* juror reliability from stability under validated semantic views, then escalates only uncertain cases to a stronger chair model.

> A reliable classifier should remain stable when a social-media post is rewritten into meaning-preserving semantic views. DA-Jury treats that invariance as a label-free reliability signal—not as extra training data.

The full research plan is in [`README/Roadmap.md`](README/Roadmap.md). The executable freeze is [`research_spec.md`](research_spec.md). Interpretation of the test campaign is in [`README/results analysis.md`](README/results%20analysis.md). Tabular artifacts live in [`Experiment Results/`](Experiment%20Results/).

---

## Research question

**Can semantic invariance under validated, label-preserving transformations provide a useful training-free reliability signal for heterogeneous LLM jurors on pragmatically difficult social-media classification?**

Secondary questions:

1. Does the resulting weighted jury improve raw classification over single models, self-consistency, and heterogeneous voting?
2. Does the composite uncertainty score rank errors without labels (selective prediction)?
3. Does routing the most uncertain items to a stronger chair improve accuracy enough to justify the extra cost?

### Contributions (paper budget: three)

1. **Validated semantic-view inference.** Literal normalization and pragmatic gloss, independently checked for meaning preservation.
2. **Semantic-invariance reliability.** Per-example juror weights from predictive stability across accepted views (Jensen–Shannon divergence).
3. **Adaptive, cost-aware adjudication.** Label-free uncertainty \(U\) ranks items; the top 20% go to Gemini 3.7 Flash.

DA-Jury is **not** claimed as the first LLM jury. The intended distinction from reliability-aware jury work such as Qian et al. (ICML 2026) is *categorical social-media classification* with *item-level* reliability from transformation stability, rather than comparative NLG judging.

---

## Method

```text
post x
  → Luna: literal + pragmatic views
  → Gemini: independent validation (accept / reject)
  → Lite, Luna, Haiku: classify original + accepted views
  → local: q_j, r_j, w_j, P_base, U = (U_H + U_J + U_V) / 3
  → Gemini 3.7 Flash on the top 20% by U  →  P_final
```

- **Views.** \(v_0\) is the original. \(v_1\) is a literal normalization; \(v_2\) is a tentative pragmatic gloss. Rejected views receive weight 0; the original always has weight 1.
- **Juror aggregation.** For juror \(j\), views are mixed into \(q_j\). Reliability \(r_j = 1 - d_j / \ln 2\) from JSD between the original-view prediction and accepted auxiliaries. Weights \(w_j \propto \varepsilon + r_j\) with \(\varepsilon = 0.1\) (equal weights if no auxiliary view was accepted). \(P_{\mathrm{base}} = \sum_j w_j q_j\).
- **Uncertainty (label-free).** Predictive entropy \(U_H\), cross-juror disagreement \(U_J\), view instability \(U_V\). Composite \(U = (U_H+U_J+U_V)/3\).
- **Chair.** Highest-\(U\) **20%** per dataset. Input: original, rubric, and shuffled anonymized jury records containing view-aggregated probabilities and reliability. Accepted-view text is not duplicated in the chair payload. \(P_{\mathrm{final}} = P_{\mathrm{Gemini}}\) on escalated items; otherwise \(P_{\mathrm{base}}\). Failed parses fall back to Base.

No fine-tuning, no task-specific embeddings, no local GPU models. All LLM calls go through [OpenRouter](https://openrouter.ai/).

### Models

| Alias | OpenRouter slug (reported: family-matched **sync**) | Role |
| --- | --- | --- |
| **Luna** | `openai/gpt-5.6-luna` | View generator + juror |
| **Lite** | `google/gemini-3.5-flash-lite` | Juror only |
| **Haiku** | `anthropic/claude-haiku-4.5` | Juror only |
| **Gemini** | `google/gemini-3.7-flash` | View validator + chair (uncertain items) |

Provider families are separated on purpose: Luna writes views, Gemini validates them (different family from the generator), Haiku never sees its own augmentations, and Gemini adjudicates only the top-20% uncertain items.

**Inference note.** The protocol prefers OpenRouter Batch (`*:batch`). In this campaign, batch jobs remained `in_progress` with zero completions, so reported numbers use concurrent **sync** chat completions with on-disk request caching (`outputs/cache/`). See `Experiment Results/08_provenance/run_notes.json`.

### Datasets

| Dataset | Split used | \(N\) | Task | Primary metric |
| --- | --- | ---: | --- | --- |
| [EDOS](https://arxiv.org/abs/2211.08412) Task A | official **test** | 4,000 | binary sexism | macro-F1 |
| [TweetEval](https://arxiv.org/abs/2010.12421) irony | official **test** | 784 | irony vs not | irony-class F1 |

Pilot freeze: 240 **dev/validation** items (60 per class × 2 datasets), seed 42, never used to retune on test labels.

### Methods compared

| ID | Method | API |
| --- | --- | --- |
| B1–B3 | Lite / Luna / Haiku zero-shot | original only |
| B4 | Homogeneous self-consistency (\(n=3\), \(T=0.7\)) | strongest routine model ×3 (reported: **Haiku**) |
| B5 | Heterogeneous soft vote | Lite + Luna + Haiku, original only |
| **M1** | **DA-Jury Base** | views + validation + invariance weights |
| **M2** | **Full DA-Jury** | M1 + Gemini on top 20% by \(U\) |
| A1 | No semantic views | = B5 |
| A2 | Equal juror weights | same views, \(w_j = 1/3\) |
| A3 | No chair | = M1 |

---

## Headline test results

Primary metrics from `Experiment Results/02_metrics/main_table.csv`, rounded to three decimals as in the camera-ready paper. F1 is macro-F1 on EDOS and irony-class F1 on TweetEval. Each Error AUROC and AURC entry is EDOS / irony. Paired tests in `03_statistics/` are joined by `example_id`.

| Method | EDOS F1 | Irony F1 | Error AUROC | AURC ↓ |
| --- | ---: | ---: | ---: | ---: |
| Lite (\(G\)) | 0.783 | 0.775 | 0.741 / 0.753 | 0.079 / 0.106 |
| Luna (\(L\)) | 0.759 | 0.814 | 0.764 / **0.813** | 0.093 / 0.068 |
| Haiku (\(H\)) | 0.768 | 0.820 | 0.642 / 0.731 | 0.122 / 0.068 |
| Self-consistency | 0.766 | 0.818 | 0.659 / 0.748 | 0.116 / 0.062 |
| Heterogeneous vote | 0.786 | 0.838 | 0.760 / 0.778 | 0.072 / 0.058 |
| DA-Jury Base | 0.803 | 0.850 | **0.808** / 0.787 | 0.050 / 0.045 |
| **Full DA-Jury** | **0.814** | **0.874** | 0.785 / 0.744 | **0.049** / **0.042** |

Relative to heterogeneous voting, Full DA-Jury gains \(+2.79\) points on EDOS (paired-bootstrap 95% CI \(+1.80,+3.79\)) and \(+3.63\) points on irony (\(+1.94,+5.43\)). Relative to Base, Full gains \(+1.05\) points on EDOS (95% CI \(+0.31,+1.77\)) and \(+2.45\) points on irony (\(+1.25,+3.76\)). The chair corrects 104 previously incorrect EDOS predictions and changes 52 correct predictions to errors; on irony the rescue/regression counts are 22/3.

**Reading.** Full is the best classifier on both primary metrics and has the lowest AURC on both datasets. Base already beats the single models, self-consistency, and heterogeneous voting on both primary F1 scores. Most of that lift is from validated views: about \(1.7\) points on EDOS and \(1.2\) points on irony over the no-view ablation. Equal weighting is higher than stability weighting by \(0.07\) points on EDOS and \(0.08\) points on irony. The pre-adjudication score has error AUROC \(0.808\) / \(0.787\); after the chair replaces the top 20%, error AUROC falls to \(0.785\) / \(0.744\) while F1 and AURC improve. Literal-view acceptance is \(97.6\%\) on EDOS and \(97.7\%\) on irony, versus \(89.9\%\) and \(93.2\%\) for pragmatic glosses.

Ledger cost (OpenRouter `usage.cost`): **~$61.47**, 70,970 unique requests (pilot + test + retries + SC). Chair is ~$0.96. Haiku dominates spend because B4 used Haiku ×3 on the full test set.

A longer mapping to the roadmap result scenarios is in [`README/results analysis.md`](README/results%20analysis.md).

---

## Repository layout

```text
configs/                 experiment.yaml, models.yaml, task rubrics
prompts/                 augmentor, validator, juror, chair (v1)
schemas/                 JSON schemas for structured outputs
src/dajury/              pipeline, OpenRouter client, eval, CLI
  pipeline/              augment → validate → juror → aggregate → U → chair
  openrouter/            batch + concurrent sync + cache
  eval/                  metrics, bootstrap/McNemar, cost, export
data/                    processed JSONL included in the repository
outputs/                 local cache and ledgers; not committed
Experiment Results/      frozen tables, figures, diagnostics for the paper
README/Roadmap.md        full scientific + engineering plan
research_spec.md         frozen thresholds, models, headline tests
Paper/                   IEEE conference LaTeX template
```

---

## Reproducing the experiment

Python **3.11+**. Package manager: [uv](https://github.com/astral-sh/uv).

```bash
uv sync
cp .env.example .env   # set OPENROUTER_API_KEY and HF_TOKEN
```

Environment (`.env.example`):

| Variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | all LLM calls |
| `HF_TOKEN` | Hugging Face download of EDOS / TweetEval |
| `DAJURY_DATA_DIR` | default `./data` |
| `DAJURY_OUTPUT_DIR` | default `./outputs` |
| `DAJURY_RUN_ID` | ledger / cache namespace |

The processed splits and the 240-example pilot are already in `data/`. Step-by-step commands, the frozen thresholds, and the result files are in [`EXPERIMENTS.md`](EXPERIMENTS.md). Rebuild from Hugging Face only if you intend to replace those files:

```bash
uv run dajury data prepare --dataset edos_a
uv run dajury data prepare --dataset tweeteval_irony
uv run dajury data pilot
```

Run and evaluate:

```bash
uv run dajury run all --split pilot --mode sync
uv run dajury run all --split test --mode sync
uv run dajury eval all
```

Stage-wise (same `--split {pilot,test}` and `--mode {sync,batch,auto}`):

```bash
uv run dajury run stage --stage {augment,validate,jurors,baselines,aggregate,chair,ablations,selfconsistency}
```

Cached request bodies in `outputs/cache/` make re-runs cheap if the prompt, schema, temperature, and model slug are unchanged. Changing `prompts/` or `configs/experiment.yaml` (`prompt_version: p3`) invalidates those keys.

Unit tests (aggregation, JSD, custom IDs; no API):

```bash
uv run pytest tests/test_core.py
```

**Cost.** A full uncached test campaign is on the order of **tens of dollars** at current OpenRouter prices; the recorded ledger is ~$61. Do not point this pipeline at all 4,784 items as a smoke test.

---

## Frozen protocol (do not retune on test)

| Knob | Value |
| --- | --- |
| Validator accept | mean \(\ge 0.90\); referent / polarity / no-new-facts \(\ge 0.70\) |
| \(\varepsilon\) | 0.1 |
| Chair fraction | 0.20 by \(U\), per dataset |
| Temperatures | augment 0.2; juror/chair 0.0; SC 0.7 |
| SC samples | 3 |
| Seeds | pilot 42; bootstrap 12345; chair juror-shuffle 20260822 |
| Prompt version | augmentor, juror, and chair `p3`; validator `p5` |

Headline confirmatory tests (Holm-corrected McNemar in `03_statistics/`): Full vs hetero; Full vs self-consistency; Base vs hetero. On the test split, validator thresholds are loaded from `Experiment Results/08_provenance/validator_freeze.json`. `configs/experiment.yaml` still lists a mean of 0.80 as the pre-freeze default.

---

## Citation

If you use this code or the experimental artifacts, please also cite the source benchmarks:

```bibtex
@inproceedings{kirk2023edos,
  title     = {SemEval-2023 Task 10: Explainable Detection of Online Sexism},
  author    = {Kirk, Hannah Rose and others},
  booktitle = {Proceedings of SemEval},
  year      = {2023}
}

@inproceedings{barbieri2020tweeteval,
  title     = {TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification},
  author    = {Barbieri, Francesco and Camacho-Collados, Jose and Espinosa Anke, Luis and Neves, Leonardo},
  booktitle = {Findings of EMNLP},
  year      = {2020}
}
```

Dataset cards used at download time: [`natural-lang-processing/sexismreddit`](https://huggingface.co/datasets/natural-lang-processing/sexismreddit) (EDOS) and [`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (irony).

---

## Status and limitations

- Reported inference is **sync + cache**, not Batch, contrary to the original cost plan.
- Self-consistency model: pilot average favored Luna; the reported B4 row is Haiku.
- Validator accept rates on test: literal \(97.6\%\) on EDOS and \(97.7\%\) on irony; pragmatic \(89.9\%\) and \(93.2\%\) (Gemini auditor, pilot-frozen mean \(\ge 0.90\)).
- A small number of original-only juror calls are missing; DA-Jury rows still cover the full 4,000 + 784 test items.
- No temperature scaling; ECE is high—calibration is diagnostic only.
- EDOS Task B/C breakdown is in `Experiment Results/06_diagnostics/edos_task_bc.json`.

Questions about the *design* belong in the roadmap; questions about *what the numbers support* belong in the results analysis.
