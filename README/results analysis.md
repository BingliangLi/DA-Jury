# DA-Jury results: paper-ready report

This is the concise source of truth for the paper. Detailed machine-readable
artifacts are under `Experiment Results/`. All paired analyses join rows by
`example_id`.

## Experimental setup

| Dataset | Test N | Task | Primary metric |
| --- | ---: | --- | --- |
| EDOS Task A | 4,000 | Sexism detection | Macro-F1 |
| TweetEval Irony | 784 | Irony detection | Irony-class F1 |

DA-Jury uses Luna to generate literal and pragmatic views, **Gemini 3.7 Flash**
to validate them (independent of the generator), and Lite/Luna/Haiku as
heterogeneous jurors. For each juror, predictions
over the original and accepted views are aggregated into \(q_j\); stability
under accepted views gives reliability \(r_j\) and weight
\(w_j \propto 0.1+r_j\). Base prediction is
\(P_{\mathrm{base}}=\sum_j w_jq_j\).

The label-free uncertainty score is
\(U=(U_H+U_J+U_V)/3\): predictive entropy, cross-juror disagreement, and view
instability. Full DA-Jury sends the highest-\(U\) 20% per dataset to Gemini 3.7
Flash and replaces \(P_{\mathrm{base}}\) with the chair distribution. The
chair receives the original, rubric, and shuffled anonymized jury records
(view-aggregated probabilities and reliability); accepted-view text is not
duplicated in the chair payload.

| ID | Method |
| --- | --- |
| B1–B3 | Lite, Luna, or Haiku zero-shot on the original |
| B4 | Haiku self-consistency, three samples at \(T=0.7\) |
| B5 | Original-only heterogeneous soft vote |
| M1 | DA-Jury Base: validated views + stability-based weights |
| M2 | Full DA-Jury: M1 + Gemini chair on top 20% by \(U\) |
| A1 | No views (= B5) |
| A2 | Equal juror weights with the same accepted views |
| A3 | No chair (= M1) |

## Pilot and freeze

The 240-item development pilot contained 120 examples per dataset (60 per
class). It verified the schema/caching path and supported continuing on the
uncertainty criterion:

| Pilot Base | Primary metric | Error AUROC | AURC↓ |
| --- | ---: | ---: | ---: |
| EDOS | 0.849 | 0.776 | 0.059 |
| Irony | 0.748 | 0.714 | 0.129 |

The test protocol then fixed \(\epsilon=0.1\), the composite-\(U\) formula,
20% chair routing, temperatures, and prompt version `p3`. Test labels were not
used to tune these thresholds.

## Main test results

Higher is better except AURC. Full DA-Jury is first on both primary metrics and
has the lowest AURC.

| Method | EDOS F1 | EDOS acc. | EDOS AUROC | EDOS AURC↓ | Irony F1 | Irony acc. | Irony AUROC | Irony AURC↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lite | 0.783 | 0.824 | 0.741 | 0.079 | 0.775 | 0.791 | 0.753 | 0.106 |
| Luna | 0.759 | 0.787 | 0.764 | 0.093 | 0.814 | 0.819 | **0.813** | 0.068 |
| Haiku | 0.768 | 0.807 | 0.642 | 0.122 | 0.820 | 0.849 | 0.731 | 0.068 |
| Self-consistency | 0.766 | 0.806 | 0.659 | 0.116 | 0.818 | 0.848 | 0.748 | 0.062 |
| Heterogeneous vote | 0.786 | 0.821 | 0.760 | 0.072 | 0.838 | 0.852 | 0.778 | 0.058 |
| DA-Jury Base | 0.803 | 0.844 | **0.808** | 0.050 | 0.850 | 0.866 | 0.787 | 0.045 |
| **Full DA-Jury** | **0.814** | **0.857** | 0.785 | **0.049** | **0.874** | **0.890** | 0.744 | **0.042** |

Lite has 3,987/4,000 EDOS and 780/784 Irony predictions; Luna has 3,991/4,000
EDOS predictions. Other rows cover the full test sets. Single-model metrics use
available rows.

## Paired inference

Metric differences are absolute percentage points from 10,000 paired bootstrap
samples. Reported \(p\)-values are Holm-adjusted exact McNemar tests.

| Comparison | Dataset | Δ primary metric (pp) | 95% CI (pp) | Adjusted \(p\) |
| --- | --- | ---: | ---: | ---: |
| Full − Base | EDOS | **+1.05** | [+0.31, +1.77] | 1.52×10⁻⁴ |
| Full − Base | Irony | **+2.45** | [+1.25, +3.76] | 4.70×10⁻⁴ |
| Full − hetero | EDOS | +2.79 | [+1.80, +3.79] | 2.65×10⁻¹⁵ |
| Full − hetero | Irony | +3.63 | [+1.94, +5.43] | 7.61×10⁻⁵ |
| Full − self-consistency | EDOS | +4.74 | [+3.65, +5.81] | 8.91×10⁻²⁵ |
| Full − self-consistency | Irony | +5.65 | [+3.07, +8.30] | 6.35×10⁻⁴ |
| Base − hetero | EDOS | +1.75 | [+0.92, +2.60] | 1.41×10⁻⁸ |
| Base − hetero | Irony | +1.18 | [−0.40, +2.85] | 0.135 |

The Full-vs-Base gains are statistically supported on both tasks. The Base
gain over original-only heterogeneous voting is supported on EDOS but not on
Irony.

## Ablations

| Method | EDOS F1 | EDOS AUROC | EDOS AURC↓ | Irony F1 | Irony AUROC | Irony AURC↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1: no views | 0.786 | 0.760 | 0.072 | 0.838 | 0.778 | 0.058 |
| A2: equal weights | **0.804** | 0.807 | 0.050 | **0.851** | 0.785 | 0.045 |
| A3: no chair | 0.803 | **0.808** | 0.050 | 0.850 | **0.787** | 0.045 |
| Full DA-Jury | **0.814** | 0.785 | **0.049** | **0.874** | 0.744 | **0.042** |

Conclusions from the ablations:

- Accepted semantic views account for a modest Base-over-hetero gain: +1.75 pp
  EDOS and +1.18 pp Irony.
- Stability-based weighting does not improve F1 over equal weighting; A2 is
  numerically 0.07/0.08 pp above Base. Transformation stability is better
  supported as an uncertainty signal than as a weighting mechanism.
- Gemini adjudication contributes +1.05 pp EDOS and +2.45 pp Irony over A3/Base.

## Selective prediction and diagnostics

| Method / coverage | EDOS retained accuracy | Irony retained accuracy |
| --- | ---: | ---: |
| Base, 100% | 0.844 | 0.866 |
| Base, 90% | 0.875 | 0.892 |
| Base, 80% | 0.898 | 0.909 |
| Full, 100% | 0.857 | 0.890 |
| Full, 90% | 0.878 | 0.907 |
| Full, 80% | 0.898 | 0.909 |

Base \(U\) is a strong error ranker (AUROC 0.808 EDOS, 0.787 Irony). Full has
the best AURC, but its inherited \(U\) ranks post-chair errors less well
(AUROC 0.785/0.744). Thus the chair improves classification and overall
risk–coverage area, not the uncertainty ranking itself.

Gemini adjudicated 800 EDOS and 157 Irony items (20% of each test set).
Relative to Base, the chair rescued **104** and regressed **52** EDOS cases; on
Irony it rescued **22** and regressed **3**. Base relative to hetero produced
**162/71** EDOS and **28/17** Irony rescues/regressions.

Validation covered 3,999 EDOS and 784 Irony items. Under the pilot-frozen Gemini
auditor (mean score ≥ 0.90), literal/pragmatic accept rates were **97.6% / 89.9%**
on EDOS and **97.7% / 93.2%** on Irony—literal views remain near-universal while
~10% of pragmatic glosses are rejected.

## EDOS Task B/C breakdown

Fine-grained EDOS labels (`source_metadata.label_category` / `label_vector`) were
evaluated locally with the predeclared taxonomy in `research_spec.md` (Task B
cells; overt vs stereotypical grouping). Full tables:
`Experiment Results/06_diagnostics/edos_task_bc.json`.

| Task B (sexist rows only) | n | Hetero recall | Base recall | Full recall |
| --- | ---: | ---: | ---: | ---: |
| 1. threats | 89 | 0.775 | 0.764 | 0.708 |
| 2. derogation | 454 | 0.954 | 0.912 | 0.903 |
| 3. animosity | 333 | 0.784 | 0.694 | 0.658 |
| 4. prejudiced discussions | 94 | 0.723 | 0.638 | 0.606 |

| Predeclared grouping (sexist) | n | Hetero recall | Base recall | Full recall |
| --- | ---: | ---: | ---: | ---: |
| Overt / lexical | 463 | 0.851 | 0.786 | 0.754 |
| Stereotypical / contextual | 418 | 0.861 | 0.818 | 0.801 |

Within sexist subclasses, **heterogeneous soft vote matches or exceeds Base/Full
on sexist-class recall**; the overall macro-F1 lift (+1.7 pp) therefore does not
concentrate in overt vs stereotypical sexism cells under this taxonomy. Do not
claim disproportionate gains on subtle/contextual EDOS categories without a
different metric or slice.

## API utilization

The reported campaign issued **76,270** unique API calls over 4,784 test items
(4,000 EDOS + 784 Irony). Call mix by pipeline stage:

| Stage | Share of API calls |
| --- | ---: |
| Juror classification | 59.1% |
| Self-consistency baseline (B4) | 19.8% |
| View validation (Gemini) | 13.2% |
| View generation (Luna) | 6.6% |
| Adaptive adjudication (chair) | 1.3% |

Full DA-Jury escalates **20%** of each test set to the chair—**957/4,784** items
(800/4,000 EDOS; 157/784 Irony), matching the frozen \(U\)-routing rule. Chair
calls are **9.3%** of all Gemini traffic (validation + adjudication combined) and
**1.3%** of total campaign calls; most compute remains in jury classification and
baselines rather than adjudication.

## Paper conclusions

1. **Full DA-Jury is the best reported classifier on both tasks.** It reaches
   0.814 EDOS macro-F1 and 0.874 Irony class F1, with significant gains over
   Base, heterogeneous voting, and self-consistency.
2. **Validated views help modestly; stability-based weighting does not.** The paper
   should attribute the Base gain to view-conditioned inference and treat
   transformation stability primarily as a reliability signal.
3. **Composite uncertainty is useful.** Base obtains strong error AUROC and
   sharply improved retained-set accuracy as coverage decreases.
4. **Adaptive Gemini adjudication is effective and selective.** It acts on the
   top-20% uncertain slice (957/4,784 items; 1.3% of API calls) with
   net-positive rescue/regression counts on both tasks.


Artifact references: `Experiment Results/02_metrics/`,
`03_statistics/statistics.json`, `04_reliability/reliability.json`,
`06_diagnostics/diagnostics.json`, `06_diagnostics/edos_task_bc.json`,
`08_provenance/validator_freeze.json`, `outputs/provenance/request_ledger.jsonl`,
and `08_provenance/`.
