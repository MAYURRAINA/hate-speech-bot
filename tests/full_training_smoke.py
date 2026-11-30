"""One-time full-dataset regression check for known classroom examples."""
from model_utils import train_detector, predict_text

bundle = train_detector(progress_callback=print)

examples = [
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

print("\\n--- KNOWN-CASE REGRESSION RESULTS ---")
failures = []
for name, text, expected in examples:
    predicted, score = predict_text(bundle, text)
    passed = predicted == expected
    print(
        f"{'PASS' if passed else 'FAIL'} | {name} | "
        f"expected={expected} predicted={predicted} "
        f"hate_score={score:.4f} threshold={bundle['threshold']:.4f}"
    )
    if not passed:
        failures.append(name)

print("\\nTest metrics:", bundle["metrics"])
print("Validation precision:", bundle["validation_precision"])
print("Validation recall:", bundle["validation_recall"])
print("Validation target met:", bundle["validation_target_met"])

if failures:
    raise SystemExit(
        "Known-case regression failures: " + "; ".join(failures)
    )
