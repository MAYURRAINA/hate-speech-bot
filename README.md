# Hindi + Hinglish Hate Speech Detector

A Streamlit web application for a Class XII AI/NLP project. It analyses text in English, Hindi (Devanagari), and Hinglish (Roman-script Hindi-English).

## Dataset and method

The app uses the PRISM Hinglish Hate-Speech Dataset:
https://huggingface.co/datasets/pankajbiswas6/prism-hinglish-hate-speech

The dataset card reports cleaned examples and separate train, validation, and test splits across English, Hindi, and Hinglish. Labels are binary: 0 = non-hate, 1 = hate. The dataset page displays an MIT licence; retain its attribution.

The model combines word-level TF-IDF (unigrams and bigrams) with character-level TF-IDF (2–5 character n-grams), then trains Logistic Regression. It trains on train + validation and evaluates once on the held-out test split.

## Run on your computer

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

First startup downloads the dataset from Hugging Face and trains the model. This can take a few minutes. Streamlit caches the model for the running app process.

Optional local export:

```bash
python train_model.py
```

## Publish this website

1. Open https://share.streamlit.io and sign in with GitHub.
2. Select **Create app**.
3. Choose repository **MAYURRAINA/hate-speech-bot**, branch **main**, and main file **app.py**.
4. Click **Deploy**. The first startup downloads the dataset and trains the model; allow the initial build to finish.
5. Copy the public `*.streamlit.app` URL and share it with your teacher.

Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Limitations

- Binary labels only: hate / non-hate. General profanity is not a separate class, and non-hate does not necessarily mean polite.
- The model can miss sarcasm, coded hate, regional slang, implicit attacks, or context. It can misclassify quotations, counterspeech, or reclaimed language.
- The displayed score is a model estimate, not certainty. A human should review important cases; do not use this school project for punitive decisions.
