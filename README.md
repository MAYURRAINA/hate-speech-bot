# Hindi + Hinglish Hate Speech Detector

A Streamlit web app for a Class XII AI/NLP project. It supports English, Hindi (Devanagari), and Hinglish (Roman-script Hindi-English).

## Dataset

PRISM Hinglish Hate-Speech Dataset:
https://huggingface.co/datasets/pankajbiswas6/prism-hinglish-hate-speech

The dataset card describes 29,506 cleaned examples across English, Hindi and Hinglish, with train, validation and test splits. Labels are binary: 0 = non-hate, 1 = hate. The dataset page displays an MIT licence.

## Model

- Word TF-IDF word/phrase n-grams and character n-grams (including spelling and transliteration patterns)
- Three pre-declared Logistic Regression configurations compared on the validation split
- Model configuration and threshold selected by validation macro-F1, with a minimum 65% validation-precision guardrail
- Held-out test split evaluated only after model and threshold selection
- Overall, class-wise, confusion-matrix and language-level test metrics shown in the dashboard

The model trains on the public train split plus curated supplemental examples. It compares a baseline feature set with extended word (1–3) and character (2–6) n-grams, including a class-weighted candidate. The validation split selects the best macro-F1 configuration and operating threshold. The separate test split is not used for selection.

## Run locally

\`\`\`bash
python -m pip install -r requirements.txt
streamlit run app.py
\`\`\`

First launch downloads the public dataset and trains the model. It may take a few minutes. Streamlit caches the model for the running app process.

## Deploy on Streamlit Community Cloud

1. Visit https://share.streamlit.io and sign in with GitHub.
2. Create an app.
3. Select repository MAYURRAINA/hate-speech-bot, branch main, main file app.py.
4. Deploy and wait for the initial build/training.
5. Share the generated streamlit.app URL.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Important limitations

- This is binary hate / non-hate classification. General swearing or personal insults are not a separate class.
- The validation macro-F1 threshold balances both classes but may flag more non-hateful examples than a strict precision-first threshold.
- Dataset labels can be ambiguous or imperfect; performance varies by language, dialect, context and platform.
- Sarcasm, quotations, counterspeech, reclaimed language, coded language and local slang can cause mistakes.
- A score is not certainty. The model is a classroom prototype and must not be used for automatic punishment or account bans.


## Targeted equality / counter-speech supplement

The repository includes `supplemental_training.csv`: curated, labelled English,
Hindi, and Hinglish examples expressing equality, mutual respect, and opposition
to discrimination, as well as identity-based exclusion examples labelled as hate and quoted/reporting counter-speech labelled as non-hate. These examples are weighted into the **training split only**;
validation and test data remain untouched. This is a targeted correction for
false positives involving supportive mentions of identity terms, not a guarantee
that all false positives are solved. Reboot the Streamlit app after this commit
so its cached model is retrained.


## Automated quality checks

A GitHub Actions workflow runs Python bytecode compilation and unit tests on pushes
to `main` and pull requests. Tests cover Hindi text normalization, the PRISM CSV
schema, supplemental-label conflict protection, train/validation/test leakage
prevention, precision-threshold selection, and prediction logic.


## Model cache / refresh

The Streamlit resource cache uses a model-version key. When training data or model
logic changes, increment `MODEL_VERSION` near the top of `app.py`. This forces
a fresh training run rather than reusing an old in-memory model.


## Historical v4 precision/recall setting

The deployed initial threshold target is 80% precision on the validation split. A stricter
threshold reduced false alerts but missed too much hate speech in the earlier full-dataset
check. Review the updated held-out test metrics after retraining before treating it as
useful beyond a school demonstration.


## Historical model quality audit (v4)

The full-dataset CI run completed successfully:
https://github.com/MAYURRAINA/hate-speech-bot/actions/runs/46452634840

Held-out PRISM test metrics for v4: **68.75% accuracy, 66.37% macro F1, 78.21% hate precision, and 45.38% hate recall**. The 80% validation-precision target produced 80.17% validation precision and 47.52% validation recall. These are classroom benchmark results, not production-grade performance.

Eight curated known-case checks passed, but those specific prompts are part of the supplemental training set and are not an independent generalization benchmark. See [QUALITY_AUDIT_V4.md](QUALITY_AUDIT_V4.md) for the full check report and limitations.



## Current model benchmark (v5 — December 1, 2026)

Full-dataset GitHub Actions run: https://github.com/MAYURRAINA/hate-speech-bot/actions/runs/46610492323

The selected configuration was **extended-word-1-3-char-2-6**. The threshold was 0.4921, selected on validation data. Validation precision was 71.02% and validation recall was 69.05%; the 65% validation precision guardrail was met.

Held-out PRISM test results (8,852 examples):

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

Confusion matrix (rows = actual, columns = predicted):

| | Predicted non-hate | Predicted hate |
|---|---:|---:|
| Actual non-hate | 3,570 | 1,170 |
| Actual hate | 1,352 | 2,760 |

Compared with v4 on the same held-out benchmark, v5 accuracy increased from 68.75% to 71.51%, macro F1 from 66.37% to 71.27%, and hate recall from 45.38% to 67.12%. Hate precision decreased from 78.21% to 70.23%, so v5 catches more hate but generates more false positives. This is a model-version comparison with changes to features and threshold selection, not a controlled experiment isolating one factor.

Training rows: 17,850, including 146 supplemental examples. Validation rows: 2,950. Test rows: 8,852. Eight curated equality / identity-exclusion regression checks passed; these examples are training supplements and are not independent proof of generalization.

These are educational benchmark results, not production-grade performance. Do not use this prototype for automatic punishment, account bans, or moderation without human review. See [QUALITY_AUDIT_V5.md](QUALITY_AUDIT_V5.md) for the full report.
