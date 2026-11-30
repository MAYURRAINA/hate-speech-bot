from __future__ import annotations
import re
import pandas as pd
import streamlit as st
from model_utils import DATASET_ID, predict_text, train_detector

st.set_page_config(page_title="Hindi + Hinglish Hate Speech Detector", page_icon="🛡️", layout="centered")
st.markdown("""
<style>
.block-container{max-width:960px;padding-top:2rem;padding-bottom:3rem}
.hero{padding:1.5rem;border:1px solid rgba(128,128,128,.25);border-radius:20px;
background:linear-gradient(120deg,rgba(37,99,235,.13),rgba(99,102,241,.06))}
.muted{opacity:.75;font-size:.9rem}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_model():
    return train_detector()

st.markdown("""
<div class="hero">
<div class="muted"><b>CLASS XII · ARTIFICIAL INTELLIGENCE · NLP PROJECT</b></div>
<h1>🛡️ Hate Speech Detector</h1>
<h3>Hindi · Hinglish · English</h3>
<p>Enter a sentence or social-media comment to check whether the trained model identifies identity-based hate speech.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("About this AI")
    st.write("**Dataset:** PRISM Hinglish Hate-Speech Dataset")
    st.write("**Model:** Word + character TF-IDF and Logistic Regression")
    st.write("**Labels:** 0 = Non-hate · 1 = Hate")
    threshold = st.slider("Detection threshold", 30, 80, 50, 5) / 100
    st.divider()
    st.caption("Supports dataset examples in English, Hindi (Devanagari), and Roman-script Hinglish.")
    st.caption("Educational prototype only. Important decisions need human review.")

examples = {
    "Choose a sample…": "",
    "Hindi — neutral": "हमें लोगों से उनकी जाति या धर्म के आधार पर भेदभाव नहीं करना चाहिए।",
    "Hinglish — neutral": "Aise comments se kisi community ko judge nahi karna chahiye.",
    "English — neutral": "People should be treated equally regardless of their religion.",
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

text = st.text_area("Enter text in Hindi, Hinglish, or English", key="detector_input", height=130,
                    placeholder="अपना वाक्य यहाँ लिखें… / Type your comment here…")
language = st.selectbox("Language / script", ["Auto detect", "Hindi (Devanagari)", "Hinglish (Roman Hindi)", "English"])
if language == "Auto detect":
    detected = "Hindi (Devanagari)" if re.search(r"[\\u0900-\\u097F]", text) else "Roman script (English / Hinglish)"
else:
    detected = language

with st.expander("How does the model decide?"):
    st.write("Word-level TF-IDF learns terms and short phrases. Character-level TF-IDF helps learn spelling patterns and transliteration variants. Logistic Regression predicts the hate / non-hate label.")
    st.write("The dataset is binary. Non-hate does not mean polite: general insults or profanity may not be labelled as hate. Quotation, counterspeech, sarcasm and context can still cause errors.")

if st.button("🔍 Analyse text", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Please enter a sentence first.")
    else:
        try:
            with st.spinner("First run: downloading the dataset and training the model. This can take a few minutes…"):
                bundle = get_model()
            pred, score = predict_text(bundle, text)
            st.session_state.last_result = {"prediction": pred, "score": score, "script": detected, "text": text}
        except Exception as exc:
            st.error("The model could not start. See the app logs for details.")
            st.exception(exc)

if st.session_state.get("last_result"):
    result = st.session_state.last_result
    st.divider()
    st.subheader("AI prediction")
    st.caption(f"Detected script: {result['script']}")
    if result["prediction"] == 1 and result["score"] >= threshold:
        st.error(f"🚩 HATE SPEECH — model hate score: {result['score']:.1%}")
    else:
        st.success(f"✅ NOT CLASSIFIED AS HATE — model hate score: {result['score']:.1%}")
    st.progress(min(max(result["score"], 0.0), 1.0), text="Model hate score")
    st.info("A model score is not certainty. Local slang, coded language, sarcasm, quotations, and missing context can cause mistakes.")

if st.session_state.get("last_result"):
    with st.expander("Model evaluation — held-out test set"):
        try:
            bundle = get_model()
            m = bundle["metrics"]
            a, b, c = st.columns(3)
            a.metric("Test accuracy", f"{m['accuracy']:.1%}")
            b.metric("Macro F1", f"{m['macro_f1']:.1%}")
            c.metric("Test examples", f"{bundle['test_rows']:,}")
            st.caption(f"Training examples: {bundle['train_rows']:,}. Metrics are measured on the separate held-out test split.")
            names = {"hindi":"Hindi", "hinglish":"Hinglish", "english":"English"}
            counts = pd.DataFrame([{"Language": names.get(k,k.title()), "Training examples":v} for k,v in bundle["language_counts"].items()])
            st.dataframe(counts, hide_index=True, use_container_width=True)
            with st.expander("Performance by language"):
                details = [{"Language":names.get(k,k.title()),"Test rows":v["rows"],"Accuracy":f"{v['accuracy']:.1%}","Macro F1":f"{v['macro_f1']:.1%}"} for k,v in bundle["per_language"].items()]
                if details:
                    st.dataframe(pd.DataFrame(details), hide_index=True, use_container_width=True)
        except Exception as exc:
            st.warning(f"Evaluation could not be loaded: {type(exc).__name__}: {exc}")

st.divider()
st.markdown(
    f"**Dataset:** [PRISM Hinglish Hate-Speech Dataset](https://huggingface.co/datasets/{DATASET_ID}) "
    "· The dataset page displays an MIT licence.\n\n"
    "**Important:** This model predicts two classes (hate / non-hate), not a separate abusive-language class. "
    "It is a classroom prototype and should not be used for punitive decisions."
)
