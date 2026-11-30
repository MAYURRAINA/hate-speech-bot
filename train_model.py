"""Train the multilingual PRISM classifier and export evaluation metrics."""
import json
from pathlib import Path
import joblib
from model_utils import train_detector

ROOT = Path(__file__).resolve().parent
bundle = train_detector(progress_callback=print)
joblib.dump(bundle, ROOT / "model_bundle.joblib", compress=3)
(ROOT / "evaluation_metrics.json").write_text(json.dumps(bundle["metrics"], indent=2), encoding="utf-8")
print(json.dumps(bundle["metrics"], indent=2))
