"""Multilingual hate-speech model with validation-tuned, precision-first thresholding.

Dataset labels: 0 = non-hate, 1 = hate.
The validation split selects the decision threshold; the test split is never used
for threshold selection.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

DATASET_ID = "pankajbiswas6/prism-hinglish-hate-speech"
TARGET_VALIDATION_PRECISION = 0.80
SUPPLEMENT_WEIGHT = 4


def normalize_text(value: Any) -> str:
    """Normalize Unicode and whitespace while retaining Hindi script."""
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def read_split(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Dataset split must contain text and label columns.")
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
    """Word phrases plus character patterns for spelling/transliteration variation."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=False,
                    analyzer="word",
                    ngram_range=(1, 2),
                    token_pattern=r"(?u)\b\w+\b",
                    min_df=2,
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    lowercase=False,
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=65000,
                    sublinear_tf=True,
                ),
            ),
        ],
        transformer_weights={"word": 1.0, "char": 1.2},
        n_jobs=1,
    )


def choose_precision_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_precision: float = TARGET_VALIDATION_PRECISION,
) -> tuple[float, float, float, bool]:
    """Choose the threshold with best recall while meeting target precision.

    If the validation data cannot reach the target precision, use the threshold
    with the best F0.5 score (which weights precision more heavily than recall).
    """
    candidates = np.unique(
        np.concatenate([np.linspace(0.20, 0.99, 160), scores, np.array([1.0])])
    )
    rows = []
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        beta = 0.5
        denom = beta * beta * precision + recall
        f05 = (
            (1 + beta * beta) * precision * recall / denom
            if denom > 0 else 0.0
        )
        rows.append((float(threshold), float(precision), float(recall), float(f05)))

    eligible = [row for row in rows if row[1] >= target_precision and row[2] > 0]
    if eligible:
        # Maximise recall among thresholds meeting the precision target.
        chosen = max(eligible, key=lambda row: (row[2], row[1], -row[0]))
        target_met = True
    else:
        # Safer fallback: maximise F0.5 rather than the default 0.5 threshold.
        chosen = max(rows, key=lambda row: (row[3], row[1], -row[0]))
        target_met = False

    return chosen[0], chosen[1], chosen[2], target_met


def enforce_split_disjointness(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Prevent exact-text leakage into evaluation splits.

    Validation and test must be disjoint. Any training rows that exactly occur
    in either held-out split are removed before vectorization and fitting.
    """
    validation_texts = set(validation["text"])
    test_texts = set(test["text"])
    heldout_overlap = validation_texts.intersection(test_texts)
    if heldout_overlap:
        raise ValueError(
            f"Validation and test splits share {len(heldout_overlap)} exact texts."
        )
    overlap_mask = train["text"].isin(validation_texts.union(test_texts))
    overlap_count = int(overlap_mask.sum())
    clean_train = train.loc[~overlap_mask].drop_duplicates(
        subset=["text"], keep="first"
    ).reset_index(drop=True)
    return clean_train, overlap_count


def prepare_training_data(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    supplemental: pd.DataFrame,
    weight: int = SUPPLEMENT_WEIGHT,
) -> tuple[pd.DataFrame, np.ndarray, int, int]:
    """Merge reviewed supplemental rows without leaking or overwriting labels.

    - Any supplemental text found in validation or test is excluded.
    - If supplemental text already exists in train with a conflicting label,
      it is excluded rather than changing the dataset's original label.
    - Matching-label overlaps and new supplemental rows receive extra weight.
    """
    base = train.drop_duplicates(subset=["text"], keep="first").copy().reset_index(drop=True)
    heldout = set(validation["text"]).union(set(test["text"]))
    supplemental = supplemental[~supplemental["text"].isin(heldout)].copy()

    # Drop all rows for any supplemental text that has conflicting labels
    # within the supplement itself.
    duplicate_conflict_texts = set(
        supplemental.groupby("text")["label"].nunique().loc[lambda x: x > 1].index
    )
    duplicate_conflict_mask = supplemental["text"].isin(duplicate_conflict_texts)

    existing_labels = dict(zip(base["text"], base["label"]))
    base_conflict_mask = supplemental.apply(
        lambda row: (
            row["text"] in existing_labels
            and int(existing_labels[row["text"]]) != int(row["label"])
        ),
        axis=1,
    )
    conflict_mask = duplicate_conflict_mask | base_conflict_mask
    conflicts = int(conflict_mask.sum())
    supplemental = supplemental[~conflict_mask].drop_duplicates(
        subset=["text"], keep="first"
    )

    supplemental_texts = set(supplemental["text"])
    new_rows = supplemental[~supplemental["text"].isin(set(base["text"]))]
    merged = pd.concat([base, new_rows], ignore_index=True)
    merged = merged.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    weights = np.where(
        merged["text"].isin(supplemental_texts).to_numpy(),
        float(weight),
        1.0,
    )
    return merged, weights, len(supplemental), conflicts

def train_detector(progress_callback=None) -> dict[str, Any]:
    """Train on train split, tune threshold on validation, evaluate on test."""
    if progress_callback:
        progress_callback("Downloading the PRISM dataset from Hugging Face…")

    train_file = hf_hub_download(
        repo_id=DATASET_ID, filename="data/train.csv", repo_type="dataset"
    )
    val_file = hf_hub_download(
        repo_id=DATASET_ID, filename="data/val.csv", repo_type="dataset"
    )
    test_file = hf_hub_download(
        repo_id=DATASET_ID, filename="data/test.csv", repo_type="dataset"
    )

    train = read_split(train_file)
    validation = read_split(val_file)
    test = read_split(test_file)
    train, dataset_overlap_rows_excluded = enforce_split_disjointness(
        train, validation, test
    )

    # Load curated equality / counter-speech examples and merge them
    # into TRAIN only, protecting held-out splits and conflicting original labels.
    supplement_path = Path(__file__).with_name("supplemental_training.csv")
    supplemental = read_split(str(supplement_path)) if supplement_path.exists() else pd.DataFrame(
        columns=["text", "label", "lang"]
    )
    train, sample_weights, supplemental_rows, supplemental_conflicts = prepare_training_data(
        train, validation, test, supplemental
    )

    if (
        train.empty
        or validation.empty
        or test.empty
        or train["label"].nunique() != 2
        or validation["label"].nunique() != 2
    ):
        raise ValueError("Dataset splits must contain both classes and valid text.")

    if progress_callback:
        progress_callback(
            f"Training on {len(train):,} examples; calibrating the decision "
            f"threshold on {len(validation):,} validation examples…"
        )

    vectorizer = build_features()
    x_train = vectorizer.fit_transform(train["text"].tolist())
    x_val = vectorizer.transform(validation["text"].tolist())
    x_test = vectorizer.transform(test["text"].tolist())

    # Do not use class_weight='balanced' here: it can raise positive scores
    # and over-flag the positive class in an already near-balanced dataset.
    model = LogisticRegression(
        C=1.5,
        max_iter=500,
        solver="liblinear",
        random_state=42,
    )
    model.fit(x_train, train["label"].to_numpy(), sample_weight=sample_weights)

    y_val = validation["label"].to_numpy()
    val_scores = model.predict_proba(x_val)[:, 1]
    threshold, val_precision, val_recall, target_met = choose_precision_threshold(
        y_val, val_scores
    )

    # The test split is used only after the threshold has been selected.
    y_test = test["label"].to_numpy()
    test_scores = model.predict_proba(x_test)[:, 1]
    test_predictions = (test_scores >= threshold).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "macro_f1": float(
            f1_score(y_test, test_predictions, average="macro", zero_division=0)
        ),
        "hate_precision": float(
            precision_score(y_test, test_predictions, zero_division=0)
        ),
        "hate_recall": float(
            recall_score(y_test, test_predictions, zero_division=0)
        ),
    }

    language_counts = {
        str(k): int(v) for k, v in train["lang"].value_counts().items()
    }
    per_language = {}
    for language in sorted(test["lang"].unique()):
        mask = test["lang"].to_numpy() == language
        if int(mask.sum()) >= 20:
            per_language[str(language)] = {
                "rows": int(mask.sum()),
                "accuracy": float(accuracy_score(y_test[mask], test_predictions[mask])),
                "macro_f1": float(
                    f1_score(
                        y_test[mask],
                        test_predictions[mask],
                        average="macro",
                        zero_division=0,
                    )
                ),
                "hate_precision": float(
                    precision_score(y_test[mask], test_predictions[mask], zero_division=0)
                ),
            }

    return {
        "vectorizer": vectorizer,
        "model": model,
        "threshold": float(threshold),
        "target_precision": TARGET_VALIDATION_PRECISION,
        "validation_precision": float(val_precision),
        "validation_recall": float(val_recall),
        "validation_target_met": bool(target_met),
        "metrics": metrics,
        "train_rows": int(len(train)),
        "supplemental_rows": int(supplemental_rows),
        "supplemental_conflicts_excluded": int(supplemental_conflicts),
        "dataset_train_overlap_rows_excluded": int(dataset_overlap_rows_excluded),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "language_counts": language_counts,
        "per_language": per_language,
    }


def predict_text(bundle: dict[str, Any], text: str) -> tuple[int, float]:
    cleaned = normalize_text(text)
    if not cleaned:
        raise ValueError("Please enter some text first.")
    features = bundle["vectorizer"].transform([cleaned])
    hate_score = float(bundle["model"].predict_proba(features)[0, 1])
    return (1 if hate_score >= bundle["threshold"] else 0), hate_score
