"""Multilingual hate-speech model training and inference.
Dataset: PRISM Hinglish Hate-Speech Dataset (binary labels: 0 non-hate, 1 hate).
"""
from __future__ import annotations
import re
import unicodedata
from typing import Any

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

DATASET_ID = "pankajbiswas6/prism-hinglish-hate-speech"

def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    value = unicodedata.normalize("NFKC", str(value)).lower()
    value = value.replace("’", "'").replace("‘", "'")
    return re.sub(r"\\s+", " ", value).strip()

def read_split(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Dataset split must contain 'text' and 'label' columns.")
    if "lang" not in df.columns:
        df["lang"] = "unknown"
    df = df[["text", "label", "lang"]].copy()
    df["text"] = df["text"].map(normalize_text)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df["lang"] = df["lang"].fillna("unknown").astype(str).str.lower()
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1]) & (df["text"].str.len() > 0)]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)

def build_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(
            lowercase=False, analyzer="word", ngram_range=(1, 2),
            token_pattern=r"(?u)\\b\\w+\\b", min_df=2,
            max_features=50000, sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            lowercase=False, analyzer="char_wb", ngram_range=(2, 5),
            min_df=2, max_features=65000, sublinear_tf=True
        ))
    ], transformer_weights={"word": 1.0, "char": 1.2}, n_jobs=1)

def train_detector(progress_callback=None) -> dict[str, Any]:
    if progress_callback:
        progress_callback("Downloading the PRISM dataset from Hugging Face…")
    train_file = hf_hub_download(repo_id=DATASET_ID, filename="data/train.csv", repo_type="dataset")
    val_file = hf_hub_download(repo_id=DATASET_ID, filename="data/val.csv", repo_type="dataset")
    test_file = hf_hub_download(repo_id=DATASET_ID, filename="data/test.csv", repo_type="dataset")

    train = pd.concat([read_split(train_file), read_split(val_file)], ignore_index=True)
    test = read_split(test_file)
    train = train.drop_duplicates(subset=["text"]).reset_index(drop=True)
    if train.empty or test.empty or train["label"].nunique() != 2:
        raise ValueError("The dataset does not contain both expected classes.")

    if progress_callback:
        progress_callback(f"Training on {len(train):,} examples and evaluating on {len(test):,} held-out examples…")

    vectorizer = build_features()
    x_train = vectorizer.fit_transform(train["text"].tolist())
    x_test = vectorizer.transform(test["text"].tolist())
    model = LogisticRegression(
        C=2.0, max_iter=300, class_weight="balanced",
        solver="liblinear", random_state=42
    )
    model.fit(x_train, train["label"].to_numpy())
    y_true = test["label"].to_numpy()
    pred = model.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "hate_precision": float(precision_score(y_true, pred, zero_division=0)),
        "hate_recall": float(recall_score(y_true, pred, zero_division=0)),
    }
    language_counts = {str(k): int(v) for k, v in train["lang"].value_counts().items()}
    per_language = {}
    for language in sorted(test["lang"].unique()):
        mask = test["lang"].to_numpy() == language
        if mask.sum() >= 20:
            per_language[str(language)] = {
                "rows": int(mask.sum()),
                "accuracy": float(accuracy_score(y_true[mask], pred[mask])),
                "macro_f1": float(f1_score(y_true[mask], pred[mask], average="macro", zero_division=0)),
            }
    return {
        "vectorizer": vectorizer, "model": model, "metrics": metrics,
        "train_rows": len(train), "test_rows": len(test),
        "language_counts": language_counts, "per_language": per_language
    }

def predict_text(bundle: dict[str, Any], text: str) -> tuple[int, float]:
    cleaned = normalize_text(text)
    if not cleaned:
        raise ValueError("Please enter some text first.")
    features = bundle["vectorizer"].transform([cleaned])
    score = float(bundle["model"].predict_proba(features)[0, 1])
    return (1 if score >= 0.5 else 0), score
