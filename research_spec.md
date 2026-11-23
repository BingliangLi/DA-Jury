# DA-Jury Research Specification (Frozen)

See README/Roadmap.md for the full narrative. This file freezes the executable protocol.

## Datasets
- EDOS Task A (`edos_a`): 4,000 test examples, macro-F1 primary metric
- TweetEval Irony (`tweeteval_irony`): 784 test examples, irony-class F1 primary metric

## Models
- Luna: augmentor + juror
- Lite: juror only
- Haiku: juror only (never augment/validate)
- Gemini 3.7 Flash: view validator + chair (top 20% by U)

The design uses OpenRouter batch slugs. The reported campaign used the
family-matched sync slugs after submitted batch jobs remained at zero
completions.

## Thresholds
- Validator accept (Gemini): thresholds frozen on the 240-item pilot only
  (`Experiment Results/08_provenance/validator_freeze.json`); test uses mean ≥ 0.90,
  referent/polarity/no-new-facts ≥ 0.70
- epsilon = 0.1
- Chair fraction = 0.20
- U = (U_H + U_J + U_V) / 3

## Methods
B1-B3 single model, B4 self-consistency, B5 heterogeneous soft vote,
M1 DA-Jury Base, M2 Full DA-Jury, A1-A3 ablations (cached).

## Headline comparisons (Holm-corrected)
1. Full DA-Jury vs heterogeneous soft vote
2. Full DA-Jury vs self-consistency
3. DA-Jury Base vs heterogeneous soft vote

## EDOS Task B/C analysis taxonomy (predeclared; official labels only)

Gold Task B/C already live on each EDOS row as
`source_metadata.label_category` / `label_vector`. No new classifier;
local eval only. Mapping locked **before** inspecting test deltas.

### Task B (`label_category`)
- `1. threats, plans to harm and incitement`
- `2. derogation`
- `3. animosity`
- `4. prejudiced discussions`
- `none` (non-sexist)

### Task C (`label_vector`)
Secondary table only. Report cell counts; skip inference claims when \(n\) is tiny.

### Predeclared overt vs stereotypical grouping (roadmap §N Scenario 4)

Uses official Task B categories and Task C vectors only—no invented
implicit/explicit labels:

- **Overt / lexical:** Task B `1. threats…` **or** Task C `2.2 aggressive and emotive attacks` **or** Task C `3.1 casual use of gendered slurs, profanities, and insults`
- **Stereotypical / contextual:** Task C `2.1 descriptive attacks` **or** Task C `3.2 immutable gender differences and gender stereotypes` **or** Task B `4. prejudiced discussions`

Rows matching both buckets are counted in both (not mutually exclusive).
Rows matching neither are `other_sexist` (SEXIST) or `none` (NOT_SEXIST).

### Metrics (local)
Per Task B cell and per overt/stereotypical bucket: accuracy and
sexist-class recall for B1, B5, M1, M2; rescue/regression vs hetero and
vs Base; binomial CIs. Emit `Experiment Results/06_diagnostics/edos_task_bc.json`.
