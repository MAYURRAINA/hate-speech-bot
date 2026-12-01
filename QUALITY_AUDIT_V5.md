# Model v5 quality audit

**Date:** 2026-12-01  
**Repository:** https://github.com/MAYURRAINA/hate-speech-bot  
**Full-dataset benchmark:** https://github.com/MAYURRAINA/hate-speech-bot/actions/runs/46610492323  
**Model cache version:** `validation-macro-f1-v5-2026-12-01`

## Summary

The v5 pipeline compares three pre-declared TF-IDF + Logistic Regression configurations on the PRISM validation split, selects the highest macro-F1 model, and chooses an operating threshold subject to a 65% minimum validation-precision guardrail. The held-out test split is evaluated only after those choices are fixed.

The selected model was **`extended-word-1-3-char-2-6`**. Its selected threshold was **0.4921**.

## Validation selection

| Metric | Result |
|---|---:|
| Validation precision | 71.02% |
| Validation recall | 69.05% |
| Minimum precision guardrail | 65.00% |
| Guardrail met | Yes |

The candidate search compared:
- Baseline word 1–2 and character 2–5 n-grams, C=1.5, no class weighting
- Extended word 1–3 and character 2–6 n-grams, C=1.0, no class weighting
- Extended word 1–3 and character 2–6 n-grams, C=2.0, balanced class weights

## Held-out test metrics

Test set: **8,852 examples**. The test split was not used for model or threshold selection.

| Metric | Result |
|---|---:|
| Accuracy | **71.51%** |
| Balanced accuracy | **71.22%** |
| Macro F1 | **71.27%** |
| Hate precision | 70.23% |
| Hate recall | **67.12%** |
| Hate F1 | 68.64% |
| Non-hate precision | 72.53% |
| Non-hate recall | 75.32% |

### Confusion matrix

Rows are actual classes; columns are predicted classes.

| | Predicted non-hate | Predicted hate |
|---|---:|---:|
| Actual non-hate | 3,570 | 1,170 |
| Actual hate | 1,352 | 2,760 |

This means 1,170 non-hate test examples were flagged as hate, and 1,352 hate test examples were missed.

## v4 comparison

| Metric | v4 | v5 |
|---|---:|---:|
| Accuracy | 68.75% | **71.51%** |
| Macro F1 | 66.37% | **71.27%** |
| Hate precision | **78.21%** | 70.23% |
| Hate recall | 45.38% | **67.12%** |

v5 improves accuracy by 2.76 percentage points, macro F1 by 4.90 points, and hate recall by 21.74 points. Hate precision decreases by 7.98 points. In practical terms, v5 catches substantially more hate-labelled content, but incorrectly flags more non-hate content.

This is a model-version comparison on the same held-out dataset split, not a controlled experiment isolating one change; v5 changes both the feature search and threshold-selection strategy.

## Data integrity and regression checks

- Training examples: 17,850
- Supplemental examples used: 146 (English 52, Hinglish 47, Hindi 47)
- Validation examples: 2,950
- Test examples: 8,852
- Exact training overlap rows excluded: 0
- Supplemental conflicts excluded: 0
- Curated equality / identity-exclusion regression checks: 8/8 passed
- Standard compile and unit-test workflow: passed
- Full-dataset training and held-out test workflow: passed

The eight curated examples are present in the supplemental training set. Their passing status is a regression check, not independent evidence of generalization.

## Remaining limitations

- This is a binary hate / non-hate classifier; generic profanity and personal insults are not separate classes.
- The model still misses some hate-labelled content and still produces false positives.
- Labels can be ambiguous or imperfect, and performance can vary by language, dialect, slang, spelling, and context.
- Sarcasm, quotation, counterspeech, reclaimed language, and coded language remain difficult.
- The displayed hate score is not certainty and should not be treated as a calibrated probability without separate calibration evaluation.
- Do not use this classroom prototype for automatic punishment, account bans, or unattended moderation. Human context review is required.
