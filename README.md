# Hindi + Hinglish Hate Speech Detector

A Streamlit web app for a Class XII AI/NLP project. It supports English, Hindi (Devanagari), and Hinglish (Roman-script Hindi-English).

## Dataset

PRISM Hinglish Hate-Speech Dataset:
https://huggingface.co/datasets/pankajbiswas6/prism-hinglish-hate-speech

The dataset card describes 29,506 cleaned examples across English, Hindi and Hinglish, with train, validation and test splits. Labels are binary: 0 = non-hate, 1 = hate. The dataset page displays an MIT licence.

## Model

- Word TF-IDF unigrams and bigrams
- Character TF-IDF n-grams (to learn some spelling/transliteration patterns)
- Logistic Regression without class balancing
- Precision-first decision threshold selected on the validation split
- Test metrics computed on the separate held-out test split

The model trains on the public train split plus curated supplemental examples, tunes the decision threshold on validation to target at least 80% precision, and evaluates once on the separate test split. If the validation data cannot reach the target, a precision-weighted F0.5 fallback is used. The dashboard reports validation and test metrics.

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
- A precision-first threshold reduces false positives but can increase false negatives (missed hate speech).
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


## Current precision/recall setting

The deployed initial threshold target is 80% precision on the validation split. A stricter
threshold reduced false alerts but missed too much hate speech in the earlier full-dataset
check. Review the updated held-out test metrics after retraining before treating it as
useful beyond a school demonstration.


## Latest model quality audit (v4)

The full-dataset CI run completed successfully:
https://github.com/MAYURRAINA/hate-speech-bot/actions/runs/46452634840

Held-out PRISM test metrics for v4: **68.75% accuracy, 66.37% macro F1, 78.21% hate precision, and 45.38% hate recall**. The 80% validation-precision target produced 80.17% validation precision and 47.52% validation recall. These are classroom benchmark results, not production-grade performance.

Eight curated known-case checks passed, but those specific prompts are part of the supplemental training set and are not an independent generalization benchmark. See [QUALITY_AUDIT_V4.md](QUALITY_AUDIT_V4.md) for the full check report and limitations.
