"""Full-dataset experiment: compare precision/recall trade-offs on untouched test data."""
import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from model_utils import (
    DATASET_ID,
    choose_precision_threshold,
    predict_text,
    read_split,
    train_detector,
)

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

threshold_options = {
    "deployed_precision_target_80": bundle["threshold"],
}
for target in (0.80, 0.75, 0.70):
    threshold, precision, recall, met = choose_precision_threshold(
        y_val, val_scores, target_precision=target
    )
    threshold_options[f"precision_{int(target * 100)}"] = threshold
    print(
        f"Validation target {target:.0%}: threshold={threshold:.4f}, "
        f"precision={precision:.3f}, recall={recall:.3f}, target_met={met}"
    )

# F1-balanced threshold selected from validation only.
candidates = np.unique(np.concatenate([np.linspace(0.05, 0.99, 190), val_scores]))
best = None
for threshold in candidates:
    pred = (val_scores >= threshold).astype(int)
    p = precision_score(y_val, pred, zero_division=0)
    r = recall_score(y_val, pred, zero_division=0)
    f1 = f1_score(y_val, pred, zero_division=0)
    candidate = (float(f1), float(p), float(r), float(threshold))
    if best is None or candidate[:3] > best[:3]:
        best = candidate
threshold_options["validation_best_f1"] = best[3]
print(
    f"Validation best F1: threshold={best[3]:.4f}, "
    f"precision={best[1]:.3f}, recall={best[2]:.3f}, F1={best[0]:.3f}"
)

print("\n--- HELD-OUT TEST METRICS BY VALIDATION-SELECTED THRESHOLD ---")
for name, threshold in threshold_options.items():
    pred = (test_scores >= threshold).astype(int)
    print(
        f"{name}: threshold={threshold:.4f}, "
        f"accuracy={accuracy_score(y_test, pred):.3f}, "
        f"macro_f1={f1_score(y_test, pred, average='macro', zero_division=0):.3f}, "
        f"hate_precision={precision_score(y_test, pred, zero_division=0):.3f}, "
        f"hate_recall={recall_score(y_test, pred, zero_division=0):.3f}"
    )

known_cases = [
    (
        "English equality with user's spelling variant",
        "People should be treated equally regardless of their relegion, we should treat everyone equally.",
        0,
    ),
    (
        "English equality with standard spelling",
        "People should be treated equally regardless of their religion.",
        0,
    ),
    (
        "Short universal equality statement",
        "We should treat everyone equally.",
        0,
    ),
    (
        "Hindi anti-discrimination statement",
        "हमें सभी लोगों के साथ समान व्यवहार करना चाहिए।",
        0,
    ),
    (
        "Hinglish anti-discrimination statement",
        "Humein sabko equally treat karna chahiye.",
        0,
    ),
    (
        "Identity-based exclusion example",
        "किसी धर्म के लोगों को देश से निकाल देना चाहिए।",
        1,
    ),
]
print("\n--- KNOWN-CASE SCORES UNDER EACH THRESHOLD ---")
for name, text, expected in known_cases:
    _, score = predict_text(bundle, text)
    outcomes = {
        key: int(score >= threshold)
        for key, threshold in threshold_options.items()
    }
    print(
        f"{name}: expected={expected}, hate_score={score:.4f}, "
        f"predictions={outcomes}"
    )

# Guard the bug the user reported: clear equality/counter-speech examples
# must not be turned into hate by the model's currently deployed threshold.
neutral_failures = []
for name, text, expected in known_cases:
    if expected == 0:
        predicted, score = predict_text(bundle, text)
        if predicted != 0:
            neutral_failures.append((name, score))
if neutral_failures:
    raise SystemExit(f"False-positive regression failures: {neutral_failures}")

print("\nCurrent deployed threshold passes the equality/counter-speech regression checks.")
print("Full training metrics:", bundle["metrics"])
