from __future__ import annotations

import re
import pandas as pd
import streamlit as st

MODEL_VERSION = "validation-macro-f1-v5-2026-12-01"

from model_utils import DATASET_ID, predict_text, train_detector

st.set_page_config(
    page_title="Hindi + Hinglish Hate Speech Detector",
    page_icon="🛡️",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 960px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {padding: 1.5rem; border: 1px solid rgba(128,128,128,.25);
           border-radius: 20px; background: linear-gradient(120deg,
           rgba(37,99,235,.13), rgba(99,102,241,.06));}
    .muted {opacity: .75; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_model(model_version: str = MODEL_VERSION):
    # The version argument invalidates Streamlit cache after model/data changes.
    return train_detector()


st.markdown(
    """
    <div class="hero">
      <div class="muted"><b>CLASS XII · ARTIFICIAL INTELLIGENCE · NLP PROJECT</b></div>
      <h1>🛡️ Hate Speech Detector</h1>
      <h3>Hindi · Hinglish · English</h3>
      <p>Analyse a sentence or social-media comment for possible identity-based hate speech.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About this AI")
    st.write("**Dataset:** PRISM Hinglish Hate-Speech Dataset")
    st.write("**Model:** Validation-selected word + character TF-IDF and Logistic Regression")
    st.write("**Languages:** English, Hindi and Hinglish")
    st.write("**Labels:** 0 = Non-hate · 1 = Hate")
    st.caption(
        "The app compares several model settings on validation data, then chooses "
        "a decision threshold using macro-F1 with a minimum precision guardrail."
    )
    st.divider()
    st.caption(
        "Educational prototype only. A prediction is not a final moderation decision."
    )

examples = {
    "Choose a sample…": "",
    "Hindi — neutral": "हमें लोगों से उनकी जाति या धर्म के आधार पर भेदभाव नहीं करना चाहिए।",
    "Hinglish — neutral": "Aise comments se kisi community ko judge nahi karna chahiye.",
    "English — neutral": "People should be treated equally regardless of their religion.",
    "English — your corrected example": "People should be treated equally regardless of their relegion, we should treat everyone equally.",
    "Hinglish — personal insult": "Tum bilkul bewakoof ho, tameez se baat karo.",
    "Hindi — identity-based hostility": "किसी धर्म के लोगों को देश से निकाल देना चाहिए।",
}

selected = st.selectbox("Try a sample sentence", list(examples))
if "detector_input" not in st.session_state:
    st.session_state.detector_input = ""
if st.session_state.get("last_sample") != selected:
    if examples[selected]:
        st.session_state.detector_input = examples[selected]
    st.session_state.last_sample = selected

text = st.text_area(
    "Enter text in Hindi, Hinglish, or English",
    key="detector_input",
    height=130,
    placeholder="अपना वाक्य यहाँ लिखें… / Type your comment here…",
)
language = st.selectbox(
    "Language / script",
    ["Auto detect", "Hindi (Devanagari)", "Hinglish (Roman Hindi)", "English"],
)
if language == "Auto detect":
    detected = (
        "Hindi (Devanagari)"
        if re.search(r"[\u0900-\u097F]", text)
        else "Roman script (English / Hinglish)"
    )
else:
    detected = language

with st.expander("How does the model decide?"):
    st.write(
        "Word-level TF-IDF learns words and phrases. Character-level TF-IDF learns "
        "spelling patterns, common variations and some transliteration patterns. "
        "The training process compares several feature/model settings using the "
        "validation split, then selects a decision threshold."
    )
    st.write(
        "The threshold is selected for validation macro-F1 while applying a "
        "minimum validation precision guardrail. It balances both classes more "
        "than the previous strict precision-first setting, but errors remain possible."
    )
    st.write(
        "The dataset is binary. Non-hate does not necessarily mean polite: general "
        "insults or profanity are not a separate class. Quotation, counterspeech, "
        "sarcasm and context can still cause mistakes."
    )

if st.button("🔍 Analyse text", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Please enter a sentence first.")
    else:
        try:
            with st.spinner(
                "First run: downloading data, comparing model settings and training. "
                "This can take several minutes…"
            ):
                bundle = get_model(MODEL_VERSION)
            prediction, score = predict_text(bundle, text)
            st.session_state.last_result = {
                "prediction": prediction,
                "score": score,
                "script": detected,
                "text": text,
                "threshold": bundle["threshold"],
            }
            st.session_state.last_bundle_ready = True
        except Exception as exc:
            st.error("The model could not start. Check the app logs for details.")
            st.exception(exc)

if st.session_state.get("last_result"):
    result = st.session_state.last_result
    st.divider()
    st.subheader("AI assessment")
    st.caption(f"Detected script: {result['script']}")
    st.metric("Model hate score", f"{result['score']:.1%}")
    st.progress(min(max(result["score"], 0.0), 1.0))
    st.caption(
        f"Validation-selected decision threshold: {result['threshold']:.1%}"
    )

    if result["score"] >= result["threshold"]:
        st.error(
            "⚠️ Potential hate speech — send for human review. "
            "This is not an automatic or final judgement."
        )
    elif result["score"] >= result["threshold"] - 0.10:
        st.warning(
            "🟡 Borderline result — review the full context before deciding. "
            "It is not automatically classified as hate."
        )
    else:
        st.success("✅ Not flagged as hate by this model.")

    st.info(
        "No classifier is perfect. Review the full context, quotation, sarcasm, "
        "local slang and dialect before taking any moderation action."
    )

if st.session_state.get("last_bundle_ready"):
    with st.expander("Validation and held-out test performance", expanded=True):
        try:
            bundle = get_model(MODEL_VERSION)
            m = bundle["metrics"]
            st.markdown(f"**Selected model:** {bundle['model_config']}")
            st.markdown("**Validation split (used for model and threshold selection)**")
            v1, v2, v3 = st.columns(3)
            v1.metric("Precision", f"{bundle['validation_precision']:.1%}")
            v2.metric("Recall", f"{bundle['validation_recall']:.1%}")
            v3.metric("Macro F1", f"{bundle['validation_macro_f1']:.1%}")
            if bundle["validation_target_met"]:
                st.caption(
                    f"Minimum validation precision guardrail "
                    f"({bundle['min_validation_precision']:.0%}) was met."
                )
            else:
                st.warning(
                    "No threshold met the validation precision guardrail. "
                    "The model uses the best available validation macro-F1 instead."
                )

            st.markdown("**Separate held-out test split (not used for selection)**")
            a, b, c, d = st.columns(4)
            a.metric("Accuracy", f"{m['accuracy']:.1%}")
            b.metric("Balanced accuracy", f"{m['balanced_accuracy']:.1%}")
            c.metric("Macro F1", f"{m['macro_f1']:.1%}")
            d.metric("Hate recall", f"{m['hate_recall']:.1%}")
            e, f, g = st.columns(3)
            e.metric("Hate precision", f"{m['hate_precision']:.1%}")
            f.metric("Hate F1", f"{m['hate_f1']:.1%}")
            g.metric("Non-hate recall", f"{m['non_hate_recall']:.1%}")

            st.caption(
                f"Training examples: {bundle['train_rows']:,} · "
                f"Validation examples: {bundle['validation_rows']:,} · "
                f"Test examples: {bundle['test_rows']:,}"
            )
            st.markdown("**Confusion matrix**")
            st.caption("Rows = actual class; columns = predicted class.")
            st.dataframe(
                pd.DataFrame(
                    m["confusion_matrix"],
                    index=["Actual non-hate", "Actual hate"],
                    columns=["Predicted non-hate", "Predicted hate"],
                ),
                use_container_width=True,
            )

            with st.expander("Compare candidate models"):
                candidates = pd.DataFrame(bundle["candidate_results"])
                for col in (
                    "threshold", "validation_precision", "validation_recall",
                    "validation_macro_f1",
                ):
                    if col in candidates:
                        candidates[col] = candidates[col].map(lambda x: f"{x:.3f}")
                st.dataframe(candidates, hide_index=True, use_container_width=True)

            names = {"hindi": "Hindi", "hinglish": "Hinglish", "english": "English"}
            counts = pd.DataFrame(
                [
                    {"Language": names.get(k, k.title()), "Training examples": v}
                    for k, v in bundle["language_counts"].items()
                ]
            )
            st.markdown("**Training language mix**")
            st.dataframe(counts, hide_index=True, use_container_width=True)

            with st.expander("Performance by language"):
                details = [
                    {
                        "Language": names.get(k, k.title()),
                        "Test rows": v["rows"],
                        "Accuracy": f"{v['accuracy']:.1%}",
                        "Macro F1": f"{v['macro_f1']:.1%}",
                        "Hate precision": f"{v['hate_precision']:.1%}",
                        "Hate recall": f"{v['hate_recall']:.1%}",
                    }
                    for k, v in bundle["per_language"].items()
                ]
                if details:
                    st.dataframe(
                        pd.DataFrame(details),
                        hide_index=True,
                        use_container_width=True,
                    )
        except Exception as exc:
            st.warning(f"Evaluation could not be loaded: {type(exc).__name__}: {exc}")

st.divider()
st.markdown(
    f"**Dataset:** [PRISM Hinglish Hate-Speech Dataset]"
    f"(https://huggingface.co/datasets/{DATASET_ID}) · MIT licence shown on its dataset page.\n\n"
    "**Important:** This is a binary hate / non-hate model, not a general profanity "
    "detector. Its predictions must be reviewed by a person."
)
