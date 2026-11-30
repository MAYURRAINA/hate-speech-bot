import streamlit as st
import pandas as pd
from datetime import datetime
from transformers import pipeline

# 1. ACCESSING THE TOOL (Page Configuration)
st.set_page_config(
    page_title="CBSE AI Capstone: Hate Speech Detection System",
    page_icon="🛡️",
    layout="wide"
)

# Load multilingual model (English, Hindi, Hinglish)
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="Hate-speech-CNERG/indic-abusive-allInOne-MuRIL"
    )

with st.spinner("Initializing Multilingual MuRIL AI Engine..."):
    classifier = load_model()

# Initialize Session State for Logs, Alerts, and Feedback
if "moderation_log" not in st.session_state:
    st.session_state.moderation_log = []
if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []

# 2 & 8. CUSTOMIZING PREFERENCES & SETTINGS ADJUSTMENT (Sidebar)
with st.sidebar:
    st.header("⚙️ Settings & Preferences")
    
    st.subheader("Detection Sensitivity")
    threshold = st.slider(
        "Alert Confidence Threshold (%)",
        min_value=50,
        max_value=95,
        value=65,
        help="Messages scoring above this confidence level will trigger a Hate Speech Alert."
    )
    
    preferred_lang = st.selectbox(
        "Primary Monitoring Language",
        ["All (English + Hindi + Hinglish)", "English", "Hindi (हिन्दी)", "Hinglish"]
    )
    
    st.subheader("Moderation Actions")
    auto_mask = st.checkbox("Auto-mask detected hate speech", value=True)
    show_banners = st.checkbox("Enable instant pop-up alerts", value=True)
    
    st.divider()
    st.caption("📘 Aligned with **CBSE Class 12 AI (Code 843)** Project Cookbook — Project 4: Hate Speech Detection Model")

# Header & Top Metrics
st.title("🛡️ Multilingual Hate Speech Detection & Moderation System")
st.markdown("Real-time AI content moderation for **English**, **Hindi (हिन्दी)**, and **Hinglish**.")

total_scanned = len(st.session_state.moderation_log)
total_flagged = sum(1 for item in st.session_state.moderation_log if item["Status"] == "Flagged")
pending_review = sum(1 for item in st.session_state.moderation_log if item["Decision"] == "Pending Review")

col1, col2, col3 = st.columns(3)
col1.metric("🔍 Total Messages Scanned", total_scanned)
col2.metric("🚨 Hate Speech Alerts", total_flagged)
col3.metric("⚖️ Pending Decisions", pending_review)

st.divider()

# Navigation Tabs matching CBSE Cookbook Features
tab1, tab2, tab3, tab4 = st.tabs([
    "📡 1. Real-Time Monitoring & Alerts",
    "⚖️ 2. Review & Decision-Making",
    "📊 3. Advocacy & Reporting",
    "📚 4. Educational Resources"
])

# ==========================================
# TAB 1: REAL-TIME MONITORING, ALERTS & USER FEEDBACK
# ==========================================
with tab1:
    st.subheader("Live Comment & Message Stream")
    st.write(f"**Active Filter:** `{preferred_lang}` | **Alert Threshold:** `{threshold}%`")

    # Single Message Real-Time Input
    with st.form("monitor_form", clear_on_submit=True):
        user_input = st.text_area(
            "Enter live message / social media comment to scan:",
            placeholder="Type in English, Hindi (हिन्दी), or Hinglish..."
        )
        submitted = st.form_submit_button("Scan Message in Real-Time 🚀")

    if submitted and user_input.strip():
        raw_res = classifier(user_input)
        label = raw_res["label"]
        confidence = round(raw_res["score"] * 100, 2)
        
        is_hate = (label == "LABEL_1" and confidence >= threshold)
        status = "Flagged" if is_hate else "Safe"
        decision = "Pending Review" if is_hate else "Auto-Approved"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        entry = {
            "ID": len(st.session_state.moderation_log) + 1,
            "Timestamp": timestamp,
            "Content": user_input,
            "Status": status,
            "Confidence (%)": confidence,
            "Decision": decision
        }
        st.session_state.moderation_log.insert(0, entry)

        # 4. RECEIVING ALERTS
        if is_hate:
            if show_banners:
                st.toast(f"🚨 ALERT: Hate Speech Detected ({confidence}% confidence)!", icon="🚨")
            st.error(f"🚨 **ALERT: Hate Speech / Abusive Language Detected!** (Confidence: `{confidence}%`)")
            if auto_mask:
                st.warning("🔒 **Auto-Masked Preview:** `[CONTENT HIDDEN BY AI MODERATOR — SENT FOR REVIEW]`")
        else:
            st.success(f"✅ **Safe / Respectful Speech** (Confidence: `{confidence}%`)")

    # 7. USER FEEDBACK MECHANISM
    if st.session_state.moderation_log:
        latest = st.session_state.moderation_log
        st.markdown("#### 💬 User Feedback on Latest Prediction")
        fb_col1, fb_col2, fb_col3 = st.columns([2, 2, 4])
        if fb_col1.button("👍 Accurate Prediction"):
            st.session_state.feedback_log.append({"ID": latest["ID"], "Feedback": "Accurate", "Text": latest["Content"]})
            st.toast("Thank you! Feedback recorded for model evaluation.")
        if fb_col2.button("👎 Incorrect / False Flag"):
            st.session_state.feedback_log.append({"ID": latest["ID"], "Feedback": "Incorrect", "Text": latest["Content"]})
            st.toast("Flagged for human re-training review!")

    # Batch Monitoring Option (For testing multiple comments at once)
    with st.expander("📂 Batch Real-Time Scan (Test Multiple Comments at Once)"):
        batch_text = st.text_area(
            "Paste multiple comments (one per line):",
            value="Welcome to our school community!\nTum log bilkul bekaar ho, yahan se niklo\nहम सभी को एक दूसरे का सम्मान करना चाहिए"
        )
        if st.button("Scan All Lines"):
            lines = [line.strip() for line in batch_text.split("\n") if line.strip()]
            for line in lines:
                res = classifier(line)
                is_h = (res["label"] == "LABEL_1" and round(res["score"] * 100, 2) >= threshold)
                st.session_state.moderation_log.insert(0, {
                    "ID": len(st.session_state.moderation_log) + 1,
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Content": line,
                    "Status": "Flagged" if is_h else "Safe",
                    "Confidence (%)": round(res["score"] * 100, 2),
                    "Decision": "Pending Review" if is_h else "Auto-Approved"
                })
            st.rerun()

# ==========================================
# TAB 2: REVIEWING DETECTED CONTENT & DECISION-MAKING
# ==========================================
with tab2:
    st.subheader("⚖️ Moderation Queue: Review & Decision-Making")
    
    flagged_items = [item for item in st.session_state.moderation_log if item["Status"] == "Flagged"]
    
    if not flagged_items:
        st.info("No hate speech alerts to review right now. Scan messages in Tab 1 to test.")
    else:
        for item in flagged_items:
            with st.container(border=True):
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.markdown(f"**Alert #{item['ID']}** • `{item['Timestamp']}` • Confidence: **`{item['Confidence (%)']}%`**")
                    st.write(f"**Detected Text:** {item['Content']}")
                    st.caption(f"Current Status: **{item['Decision']}**")
                with c2:
                    st.write("**Moderator Decision:**")
                    b1, b2, b3 = st.columns(3)
                    if b1.button("✅ Approve", key=f"app_{item['ID']}"):
                        item["Decision"] = "Approved (False Alarm)"
                        st.rerun()
                    if b2.button("🙈 Mask", key=f"mask_{item['ID']}"):
                        item["Decision"] = "Masked / Warning Issued"
                        st.rerun()
                    if b3.button("🗑️ Block", key=f"del_{item['ID']}"):
                        item["Decision"] = "Deleted & User Blocked"
                        st.rerun()

    st.subheader("📋 Full Activity Log")
    if st.session_state.moderation_log:
        df = pd.DataFrame(st.session_state.moderation_log)
        st.dataframe(df, use_container_width=True)

# ==========================================
# TAB 3: ADVOCACY AND REPORTING
# ==========================================
with tab3:
    st.subheader("📢 Advocacy & Official Incident Reporting")
    st.write("Generate downloadable moderation evidence reports or report severe online harassment to official authorities.")

    col_rep1, col_rep2 = st.columns(2)
    
    with col_rep1:
        st.markdown("### 📥 Export Incident Report")
        if st.session_state.moderation_log:
            report_df = pd.DataFrame(st.session_state.moderation_log)
            csv_data = report_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Full Audit Report (CSV)",
                data=csv_data,
                file_name=f"hate_speech_report_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
        else:
            st.info("Scan messages first to generate a downloadable incident report.")

        st.markdown("### ✍️ Pledge Against Online Hate")
        if st.button("🤝 Take the Digital Respect Pledge"):
            st.balloons()
            st.success("Thank you for standing up for an inclusive, hate-free digital space!")

    with col_rep2:
        st.markdown("### 🚨 Official Reporting Channels (India)")
        st.info(
            "**1. National Cyber Crime Reporting Portal:**\n"
            "Report severe cyberbullying, hate speech, or online threats at [cybercrime.gov.in](https://cybercrime.gov.in) or dial **1930**.\n\n"
            "**2. Platform Reporting:**\n"
            "Use the downloaded CSV log as timestamped evidence when reporting abusive accounts on social media platforms."
        )



