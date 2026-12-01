import numpy as np
import pandas as pd
import pytest

from model_utils import (
    normalize_text,
    read_split,
    prepare_training_data,
    enforce_split_disjointness,
    choose_precision_threshold,
    choose_balanced_threshold,
    predict_text,
)


def frame(rows):
    return pd.DataFrame(rows, columns=["text", "label", "lang"])


def test_normalize_text_preserves_hindi_and_fixes_whitespace():
    source = "  PEOPLE   should be equal ।  "
    assert normalize_text(source) == "people should be equal ।"
    assert normalize_text("हमें सबका सम्मान करना चाहिए।") == "हमें सबका सम्मान करना चाहिए।"


def test_read_split_accepts_expected_prism_schema(tmp_path):
    path = tmp_path / "split.csv"
    pd.DataFrame({
        "text": ["Hello", "हिंदी वाक्य", None, "empty"],
        "label": [0, 1, 0, None],
        "lang": ["english", "hindi", "english", "unknown"],
    }).to_csv(path, index=False)
    loaded = read_split(str(path))
    assert list(loaded["label"]) == [0, 1]
    assert list(loaded["lang"]) == ["english", "hindi"]


def test_supplement_does_not_leak_or_override_conflicting_labels():
    train = frame([
        ("same neutral", 0, "english"),
        ("conflict phrase", 1, "english"),
        ("base hate", 1, "english"),
    ])
    validation = frame([("heldout val", 0, "english")])
    test = frame([("heldout test", 1, "english")])
    supplemental = frame([
        ("same neutral", 0, "english"),          # matching label; boost weight
        ("conflict phrase", 0, "english"),       # conflicting label; exclude
        ("heldout val", 0, "english"),           # held-out overlap; exclude
        ("heldout test", 0, "english"),          # held-out overlap; exclude
        ("new counter speech", 0, "english"),    # new training example
    ])

    merged, weights, supplemental_rows, conflicts = prepare_training_data(
        train, validation, test, supplemental, weight=4
    )
    labels = dict(zip(merged["text"], merged["label"]))
    weight_by_text = dict(zip(merged["text"], weights))

    assert labels["conflict phrase"] == 1
    assert "heldout val" not in labels
    assert "heldout test" not in labels
    assert labels["new counter speech"] == 0
    assert weight_by_text["same neutral"] == 4
    assert weight_by_text["new counter speech"] == 4
    assert weight_by_text["base hate"] == 1
    assert supplemental_rows == 2
    assert conflicts == 1


def test_precision_threshold_meets_target_when_possible():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.05, 0.10, 0.22, 0.72, 0.83, 0.95])
    threshold, precision, recall, met = choose_precision_threshold(
        y_true, scores, target_precision=0.90
    )
    assert met is True
    assert precision >= 0.90
    assert recall > 0
    assert threshold > 0.22


def test_precision_threshold_handles_no_separable_data_without_crashing():
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([0.4, 0.4, 0.4, 0.4])
    threshold, precision, recall, met = choose_precision_threshold(
        y_true, scores, target_precision=0.99
    )
    assert 0 <= threshold <= 1
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert isinstance(met, bool)


class FakeVectorizer:
    def transform(self, rows):
        assert len(rows) == 1
        return rows


class FakeClassifier:
    def predict_proba(self, rows):
        return np.array([[0.85, 0.15]])


def test_predict_text_uses_bundle_threshold_and_returns_score():
    bundle = {
        "vectorizer": FakeVectorizer(),
        "model": FakeClassifier(),
        "threshold": 0.60,
    }
    prediction, score = predict_text(bundle, "A neutral statement")
    assert prediction == 0
    assert score == pytest.approx(0.15)


def test_predict_text_rejects_blank_input():
    bundle = {
        "vectorizer": FakeVectorizer(),
        "model": FakeClassifier(),
        "threshold": 0.60,
    }
    with pytest.raises(ValueError):
        predict_text(bundle, "   ")


def test_train_rows_overlapping_heldout_are_removed():
    train = frame([
        ("training-only", 0, "english"),
        ("also-in-validation", 1, "english"),
        ("also-in-test", 0, "hindi"),
    ])
    validation = frame([("also-in-validation", 1, "english")])
    test = frame([("also-in-test", 0, "hindi")])
    clean, removed = enforce_split_disjointness(train, validation, test)
    assert set(clean["text"]) == {"training-only"}
    assert removed == 2


def test_validation_and_test_overlap_fails_closed():
    train = frame([("training-only", 0, "english")])
    validation = frame([("duplicate-heldout", 0, "english")])
    test = frame([("duplicate-heldout", 1, "english")])
    with pytest.raises(ValueError, match="share 1 exact texts"):
        enforce_split_disjointness(train, validation, test)


def test_supplemental_csv_is_valid_and_contains_the_reported_false_positive():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "supplemental_training.csv"
    supplement = pd.read_csv(path)
    assert {"text", "label", "lang"}.issubset(supplement.columns)
    assert len(supplement) >= 120
    assert set(supplement["label"].unique()).issubset({0, 1})
    assert {0, 1}.issubset(set(supplement["label"].unique()))
    assert {"english", "hindi", "hinglish"}.issubset(set(supplement["lang"].unique()))
    examples = set(supplement["text"].astype(str).str.lower())
    assert any("treated equally regardless of their relegion" in x for x in examples)


def test_conflicting_duplicates_inside_supplement_are_excluded():
    train = frame([("base neutral", 0, "english"), ("base hate", 1, "english")])
    validation = frame([("validation", 0, "english")])
    test = frame([("test", 1, "english")])
    supplemental = frame([
        ("conflicting new phrase", 0, "english"),
        ("conflicting new phrase", 1, "english"),
        ("safe new phrase", 0, "english"),
    ])
    merged, weights, n_supp, conflicts = prepare_training_data(
        train, validation, test, supplemental
    )
    assert "conflicting new phrase" not in set(merged["text"])
    assert "safe new phrase" in set(merged["text"])
    assert conflicts == 2


def test_streamlit_app_starts_without_downloading_dataset():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert len(app.exception) == 0, [item.message for item in app.exception]



def test_balanced_threshold_respects_precision_guardrail_and_returns_macro_f1():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.03, 0.12, 0.28, 0.48, 0.52, 0.66, 0.81, 0.94])
    threshold, precision, recall, macro_f1, met = choose_balanced_threshold(
        y_true, scores, min_precision=0.65
    )
    assert 0 <= threshold <= 1
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert 0 <= macro_f1 <= 1
    assert isinstance(met, bool)
    if met:
        assert precision >= 0.65


def test_balanced_threshold_falls_back_when_guardrail_is_unattainable():
    y_true = np.array([0, 1, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    threshold, precision, recall, macro_f1, met = choose_balanced_threshold(
        y_true, scores, min_precision=0.99
    )
    assert 0 <= threshold <= 1
    assert 0 <= precision <= 1
    assert 0 <= recall <= 1
    assert 0 <= macro_f1 <= 1
    assert met is False
