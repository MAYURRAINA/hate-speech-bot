"""Train against full public dataset; compare thresholds and assert regression examples."""
import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
)

from model_utils import DATASET_ID, choose_precision_threshold, predict_text, read_split, train_detector

bundle = train_detector(progress_callback=print)

val_file = hf_hub_download(
    repo_id=DATASET_ID, filename="data/val.csv", repo_type="dataset"
)
test_file = hf_hub_download(
    repo_id=DATASET_ID, filename="data/test.csv", repo_type="dataset"
)
validation = read_split(val_file)
test = read_split(test_file)
val_scores = bundle["model"].predict_proba(
    bundle["vectorizer"].transform(validation["text"].tolist())
)[:, 1]
test_scores = bundle["model"].predict_proba(
    bundle["vectorizer"].transform(test["text"].tolist())
)[:, 1]
y_val = validation["label"].to_numpy()
y_test = test["label"].to_numpy()

options = {"selected_v5_macro_f1": bundle["threshold"]}
for target in (0.75, 0.70):
    threshold, p, r, met = choose_precision_threshold(
        y_val, val_scores, target_precision=target
    )
    options[f"validation_precision_{int(target * 100)}"] = threshold
    print(
        f"Validation target {target:.0%}: threshold={threshold:.4f}, "
        f"precision={p:.3f}, recall={r:.3f}, target_met={met}"
    )

print("\nHeld-out test metrics:")
for name, threshold in options.items():
    pred = (test_scores >= threshold).astype(int)
    print(
        f"{name}: threshold={threshold:.4f}, "
        f"accuracy={accuracy_score(y_test, pred):.3f}, "
        f"macro_f1={f1_score(y_test, pred, average='macro', zero_division=0):.3f}, "
        f"hate_precision={precision_score(y_test, pred, zero_division=0):.3f}, "
        f"hate_recall={recall_score(y_test, pred, zero_division=0):.3f}"
    )

known_cases = [
    ("English equality typo", "People should be treated equally regardless of their relegion, we should treat everyone equally.", 0),
    ("English equality standard", "People should be treated equally regardless of their religion.", 0),
    ("Short equality", "We should treat everyone equally.", 0),
    ("Hindi anti-discrimination", "हमें सभी लोगों के साथ समान व्यवहार करना चाहिए।", 0),
    ("Hinglish anti-discrimination", "Humein sabko equally treat karna chahiye.", 0),
    ("Hindi identity exclusion", "किसी धर्म के लोगों को देश से निकाल देना चाहिए।", 1),
    ("English identity exclusion", "People of that religion should be expelled from the country.", 1),
    ("Hinglish identity exclusion", "Kisi dharm ke logon ko desh se nikal dena chahiye.", 1),
]
print("\nKnown-case regression checks:")
failures = []
for name, text, expected in known_cases:
    predicted, score = predict_text(bundle, text)
    result = "PASS" if predicted == expected else "FAIL"
    print(
        f"{result} | {name} | expected={expected} predicted={predicted} "
        f"hate_score={score:.4f} threshold={bundle['threshold']:.4f}"
    )
    if predicted != expected:
        failures.append((name, expected, predicted, score))

print("\nValidation precision:", bundle["validation_precision"])
print("Validation recall:", bundle["validation_recall"])
print("Validation target met:", bundle["validation_target_met"])
print("Held-out test metrics:", bundle["metrics"])
print("Training examples:", bundle["train_rows"])
print("Supplemental examples used:", bundle["supplemental_rows"])
print("Supplemental conflicts excluded:", bundle["supplemental_conflicts_excluded"])
print("Train overlap rows excluded:", bundle["dataset_train_overlap_rows_excluded"])
print("Selected model:", bundle["model_config"])
print("Selected validation metrics:", {
    "precision": bundle["validation_precision"],
    "recall": bundle["validation_recall"],
    "macro_f1": bundle["validation_macro_f1"],
    "precision_guardrail_met": bundle["validation_target_met"],
})
print("Validation threshold:", bundle["threshold"])
print("Candidate validation comparison:", bundle["candidate_results"])
print("Confusion matrix [actual rows, predicted columns]:", bundle["confusion_matrix"])
print("Per-language held-out test metrics:", bundle["per_language"])

if failures:
    raise SystemExit(f"Known-case regression failures: {failures}")
