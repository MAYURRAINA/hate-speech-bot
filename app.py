import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Multilingual Hate Speech Detector", page_icon="🛡️")
st.title("🛡️ Multilingual Hate Speech Detection Bot")
st.write("Detects hate speech & abusive content in **English**, **Hindi (हिन्दी)**, and **Hinglish**.")

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="Hate-speech-CNERG/indic-abusive-allInOne-MuRIL"
    )

with st.spinner("Loading AI model... (Takes ~1 minute on first run)"):
    classifier = load_model()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Type any message in English, Hindi, or Hinglish, and I will check if it contains hate speech."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Enter text to analyze..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    result = classifier(prompt)[0]
    label = result["label"]
    confidence = round(result["score"] * 100, 2)

    if label == "LABEL_1":
        reply = f"🚨 **Hate Speech / Abusive Content Detected** (Confidence: `{confidence}%`)"
    else:
        reply = f"✅ **Safe / Normal Speech** (Confidence: `{confidence}%`)"

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)

