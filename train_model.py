"""Train the selected multilingual classifier and export reproducible metrics."""
import json
from pathlib import Path

import joblib

from model_utils import train_detector

ROOT = Path(__file__).resolve().parent
bundle = train_detector(progress_callback=print)
joblib.dump(bundle, ROOT / "model_bundle.joblib", compress=3)

report = {
    "selected_model": bundle["model_config"],
    "candidate_validation_results": bundle["candidate_results"],
    "metrics": bundle["metrics"],
    "confusion_matrix": bundle["confusion_matrix"],
    "threshold": bundle["threshold"],
    "minimum_validation_precision_guardrail": bundle["min_validation_precision"],
    "actual_validation_precision": bundle["validation_precision"],
    "actual_validation_recall": bundle["validation_recall"],
    "actual_validation_macro_f1": bundle["validation_macro_f1"],
    "validation_precision_guardrail_met": bundle["validation_target_met"],
    "training_rows": bundle["train_rows"],
    "supplemental_rows_used": bundle["supplemental_rows"],
    "supplemental_conflicts_excluded": bundle["supplemental_conflicts_excluded"],
    "dataset_train_overlap_rows_excluded": bundle["dataset_train_overlap_rows_excluded"],
    "validation_rows": bundle["validation_rows"],
    "test_rows": bundle["test_rows"],
    "training_language_counts": bundle["language_counts"],
    "test_metrics_by_language": bundle["per_language"],
}
(ROOT / "evaluation_metrics.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(report, indent=2, ensure_ascii=False))
