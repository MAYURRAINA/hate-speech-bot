"""Multilingual hate-speech classifier with validation-selected model and threshold.

Labels: 0 = non-hate, 1 = hate. The validation split selects the model
configuration and operating threshold. The held-out test split is evaluated
only after both choices have been locked.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DATASET_ID = "pankajbiswas6/prism-hinglish-hate-speech"
MIN_VALIDATION_PRECISION = 0.65
SUPPLEMENT_WEIGHT = 4

# Small, pre-declared search space: feature variants help spelling,
# transliteration and phrase context without using the test split.
MODEL_CONFIGS = (
    {
        "name": "baseline-word-1-2-char-2-5",
        "word_ngrams": (1, 2),
        "char_ngrams": (2, 5),
        "word_features": 50000,
        "char_features": 65000,
        "char_weight": 1.2,
        "C": 1.5,
        "class_weight": None,
    },
    {
        "name": "extended-word-1-3-char-2-6",
        "word_ngrams": (1, 3),
        "char_ngrams": (2, 6),
        "word_features": 70000,
        "char_features": 90000,
        "char_weight": 1.35,
        "C": 1.0,
        "class_weight": None,
    },
    {
        "name": "extended-balanced-word-1-3-char-2-6",
        "word_ngrams": (1, 3),
        "char_ngrams": (2, 6),
        "word_features": 70000,
        "char_features": 90000,
        "char_weight": 1.35,
        "C": 2.0,
        "class_weight": "balanced",
    },
)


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


def build_features(
    word_ngrams: tuple[int, int] = (1, 2),
    char_ngrams: tuple[int, int] = (2, 5),
    word_features: int = 50000,
    char_features: int = 65000,
    char_weight: float = 1.2,
) -> FeatureUnion:
    """Build word and character features for English, Hindi and Hinglish."""
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=False,
                    analyzer="word",
                    ngram_range=word_ngrams,
                    token_pattern=r"(?u)\b\w+\b",
                    min_df=2,
                    max_features=word_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    lowercase=False,
                    analyzer="char_wb",
                    ngram_range=char_ngrams,
                    min_df=2,
                    max_features=char_features,
                    sublinear_tf=True,
                ),
            ),
        ],
        transformer_weights={"word": 1.0, "char": char_weight},
        n_jobs=1,
    )


def choose_precision_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_precision: float = 0.80,
) -> tuple[float, float, float, bool]:
    """Legacy helper retained for comparison and backwards-compatible tests."""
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
        chosen = max(eligible, key=lambda row: (row[2], row[1], -row[0]))
        target_met = True
    else:
        chosen = max(rows, key=lambda row: (row[3], row[1], -row[0]))
        target_met = False
    return chosen[0], chosen[1], chosen[2], target_met


def choose_balanced_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    min_precision: float = MIN_VALIDATION_PRECISION,
) -> tuple[float, float, float, float, bool]:
    """Maximise validation macro-F1 while applying a precision guardrail."""
    candidates = np.unique(
        np.concatenate([np.linspace(0.05, 0.99, 190), scores, np.array([1.0])])
    )
    rows = []
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        macro_f1 = f1_score(
            y_true, pred, average="macro", zero_division=0
        )
        accuracy = accuracy_score(y_true, pred)
        rows.append(
            (float(threshold), float(precision), float(recall),
             float(macro_f1), float(accuracy))
        )

    eligible = [
        row for row in rows
        if row[1] >= min_precision and row[2] > 0
    ]
    target_met = bool(eligible)
    pool = eligible if eligible else rows
    # Macro-F1 balances both classes. Tie-break toward accuracy, then
    # precision, then the more conservative (higher) threshold.
    chosen = max(pool, key=lambda row: (row[3], row[4], row[1], row[0]))
    return chosen[0], chosen[1], chosen[2], chosen[3], target_met


def enforce_split_disjointness(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Prevent exact-text leakage into validation or test."""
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
    """Merge reviewed supplemental data without leakage or label overrides."""
    base = train.drop_duplicates(
        subset=["text"], keep="first"
    ).copy().reset_index(drop=True)
    heldout = set(validation["text"]).union(set(test["text"]))
    supplemental = supplemental[~supplemental["text"].isin(heldout)].copy()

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
    new_rows = supplemental[
        ~supplemental["text"].isin(set(base["text"]))
    ]
    merged = pd.concat([base, new_rows], ignore_index=True)
    merged = merged.drop_duplicates(
        subset=["text"], keep="first"
    ).reset_index(drop=True)

    weights = np.where(
        merged["text"].isin(supplemental_texts).to_numpy(),
        float(weight),
        1.0,
    )
    return merged, weights, len(supplemental), conflicts


def _test_metrics(
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> tuple[dict[str, Any], list[list[int]]]:
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "non_hate_precision": float(
            precision_score(y_true, predictions, pos_label=0, zero_division=0)
        ),
        "non_hate_recall": float(
            recall_score(y_true, predictions, pos_label=0, zero_division=0)
        ),
        "hate_precision": float(
            precision_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "hate_recall": float(
            recall_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "hate_f1": float(
            f1_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "confusion_matrix": matrix.astype(int).tolist(),
    }
    return metrics, matrix.astype(int).tolist()


def train_detector(progress_callback=None) -> dict[str, Any]:
    """Select features and threshold on validation; evaluate once on held-out test."""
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

    supplement_path = Path(__file__).with_name("supplemental_training.csv")
    supplemental = (
        read_split(str(supplement_path))
        if supplement_path.exists()
        else pd.DataFrame(columns=["text", "label", "lang"])
    )
    train, sample_weights, supplemental_rows, supplemental_conflicts = (
        prepare_training_data(train, validation, test, supplemental)
    )

    if (
        train.empty or validation.empty or test.empty
        or train["label"].nunique() != 2
        or validation["label"].nunique() != 2
    ):
        raise ValueError("Dataset splits must contain both classes and valid text.")

    if progress_callback:
        progress_callback(
            f"Comparing {len(MODEL_CONFIGS)} model settings on "
            f"{len(train):,} training and {len(validation):,} validation examples…"
        )

    y_train = train["label"].to_numpy()
    y_val = validation["label"].to_numpy()
    best = None
    candidate_results = []

    for config in MODEL_CONFIGS:
        if progress_callback:
            progress_callback(f"Validation search: {config['name']}…")

        vectorizer = build_features(
            word_ngrams=config["word_ngrams"],
            char_ngrams=config["char_ngrams"],
            word_features=config["word_features"],
            char_features=config["char_features"],
            char_weight=config["char_weight"],
        )
        x_train = vectorizer.fit_transform(train["text"].tolist())
        x_val = vectorizer.transform(validation["text"].tolist())
        model = LogisticRegression(
            C=config["C"],
            class_weight=config["class_weight"],
            max_iter=700,
            solver="liblinear",
            random_state=42,
        )
        model.fit(x_train, y_train, sample_weight=sample_weights)
        val_scores = model.predict_proba(x_val)[:, 1]
        threshold, val_precision, val_recall, val_macro_f1, target_met = (
            choose_balanced_threshold(y_val, val_scores)
        )
        candidate = {
            "config": config,
            "vectorizer": vectorizer,
            "model": model,
            "val_scores": val_scores,
            "threshold": threshold,
            "validation_precision": val_precision,
            "validation_recall": val_recall,
            "validation_macro_f1": val_macro_f1,
            "validation_target_met": target_met,
        }
        candidate_results.append({
            "name": config["name"],
            "threshold": float(threshold),
            "validation_precision": float(val_precision),
            "validation_recall": float(val_recall),
            "validation_macro_f1": float(val_macro_f1),
            "precision_guardrail_met": bool(target_met),
        })
        if best is None or (
            val_macro_f1, val_precision, -threshold
        ) > (
            best["validation_macro_f1"],
            best["validation_precision"],
            -best["threshold"],
        ):
            best = candidate

    assert best is not None
    if progress_callback:
        progress_callback(
            f"Selected {best['config']['name']}; evaluating held-out test split…"
        )

    # The test split is never used in candidate or threshold selection.
    x_test = best["vectorizer"].transform(test["text"].tolist())
    y_test = test["label"].to_numpy()
    test_scores = best["model"].predict_proba(x_test)[:, 1]
    test_predictions = (test_scores >= best["threshold"]).astype(int)
    metrics, confusion = _test_metrics(y_test, test_predictions)

    per_language = {}
    for language in sorted(test["lang"].unique()):
        mask = test["lang"].to_numpy() == language
        if int(mask.sum()) >= 20:
            lang_metrics, _ = _test_metrics(y_test[mask], test_predictions[mask])
            per_language[str(language)] = {
                "rows": int(mask.sum()),
                **lang_metrics,
            }

    language_counts = {
        str(k): int(v) for k, v in train["lang"].value_counts().items()
    }
    return {
        "vectorizer": best["vectorizer"],
        "model": best["model"],
        "threshold": float(best["threshold"]),
        "model_config": best["config"]["name"],
        "candidate_results": candidate_results,
        "min_validation_precision": MIN_VALIDATION_PRECISION,
        "validation_precision": float(best["validation_precision"]),
        "validation_recall": float(best["validation_recall"]),
        "validation_macro_f1": float(best["validation_macro_f1"]),
        "validation_target_met": bool(best["validation_target_met"]),
        "metrics": metrics,
        "confusion_matrix": confusion,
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
