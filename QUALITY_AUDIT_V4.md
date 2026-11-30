# Model v4 quality audit

**Repository:** https://github.com/MAYURRAINA/hate-speech-bot  
**Full-dataset CI run:** https://github.com/MAYURRAINA/hate-speech-bot/actions/runs/46452634840  
**Model cache version:** `counter-speech-v4-2026-11-30`

## Automated checks

- Python 3.11 dependency installation: passed.
- Python compilation for `app.py`, `model_utils.py`, `train_model.py`, and `tests/`: passed.
- Unit and application startup suite: 12 tests passed.
- Full PRISM dataset download and model training: passed.
- Data integrity: 0 exact training overlaps removed; 0 supplemental conflicts excluded in this run.
- Curated regression checks: 8 of 8 passed (5 non-hate equality/counter-speech, 3 hate identity-exclusion examples).

## Training and threshold

- Base PRISM train split plus supplemental examples: 17,850 training rows.
- Supplemental examples used: 146 (non-hate: 79, hate: 67).
- Validation examples: 2,950.
- Decision threshold: 0.6566, selected on validation data for an 80% precision target.
- Validation precision: 80.17%.
- Validation recall: 47.52%.

The held-out test split was not used to select the threshold.

## Held-out test results

| Metric | Result |
|---|---:|
| Accuracy | 68.75% |
| Macro F1 | 66.37% |
| Hate precision | 78.21% |
| Hate recall | 45.38% |

Interpretation: the model catches fewer than half of the hate-labelled examples in the held-out test set at this threshold. A hate precision of 78.21% also means that some flagged examples will still be false positives. The system is an educational prototype, not a reliable automatic moderation or enforcement system.

## Comparison with prior v3 run

The earlier 90%-precision-target run measured 60.98% test accuracy, 51.55% macro F1, 89.45% hate precision, and 18.14% hate recall. The v4 configuration trades some precision for substantially higher recall and macro F1. The two runs used different supplemental training examples, so this is a model-version comparison, not a controlled experiment isolating one change.

## Regression examples

The smoke test checks:
- English equality text with the user's spelling variant `relegion`.
- Standard English equality text.
- A short universal equality statement.
- Hindi anti-discrimination text.
- Hinglish anti-discrimination text.
- Hindi, English, and Hinglish identity-exclusion examples.

Important: these hand-curated regression prompts are included in the supplemental training set. Passing them verifies that the known examples are handled as intended, but it is not independent evidence of generalization. The held-out PRISM test metrics above provide the independent benchmark check.

## Current supplemental language mix

- english: 52
- hinglish: 47
- hindi: 47

## Remaining limitations

- Binary hate / non-hate labels; general profanity is not a separate class.
- Performance varies by language, spelling, slang, dialect, and context.
- Quotation, counterspeech, sarcasm, and reclaimed language can still cause mistakes.
- Do not use the score alone to remove content, punish a person, or ban an account. A human must review context.
- Any future training-set edits should be followed by the unit suite and the full-dataset integration job.
