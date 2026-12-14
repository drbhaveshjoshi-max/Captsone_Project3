import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="Social Media & Emotional Well-Being",
    page_icon="🧠",
    layout="wide"
)

# --- Constants ---
MODEL_PATH = "best_emotion_classifier.joblib"
ENCODER_PATH = "emotion_label_encoder.joblib"

EMOTION_META = {
    "Happiness": {"emoji": "😊", "color": "#2E7D32", "note": "Positive engagement and balanced usage patterns detected."},
    "Neutral":   {"emoji": "😐", "color": "#546E7A", "note": "Steady, moderate usage with no strong emotional skew."},
    "Boredom":   {"emoji": "🥱", "color": "#F9A825", "note": "Passive scrolling indicators are elevated relative to interaction."},
    "Anxiety":   {"emoji": "😰", "color": "#EF6C00", "note": "High screen time or engagement pressure patterns detected."},
    "Sadness":   {"emoji": "😔", "color": "#1565C0", "note": "Lower active engagement relative to usage duration."},
    "Anger":     {"emoji": "😠", "color": "#C62828", "note": "High-intensity interaction patterns associated with frustration."}
}

PLATFORMS = ["Instagram", "Twitter", "Facebook", "LinkedIn", "Snapchat", "Whatsapp", "Telegram"]
GENDERS = ["Female", "Male", "Non-binary"]


# --- Load Artifacts ---
@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        return None, None
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return model, encoder


def build_feature_dataframe(age, gender, platform, usage_mins, posts, likes, comments, messages):
    total_eng = likes + comments
    return pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Platform": platform,
        "Daily_Usage_Time (minutes)": usage_mins,
        "Posts_Per_Day": posts,
        "Likes_Received_Per_Day": likes,
        "Comments_Received_Per_Day": comments,
        "Messages_Sent_Per_Day": messages,
        "Total_Engagement": total_eng,
        "Engagement_Per_Post": total_eng / (posts + 1),
        "Likes_Per_Minute": likes / (usage_mins + 1),
        "Messages_Per_Minute": messages / (usage_mins + 1),
    }])


# --- Header ---
st.title("🧠 Social Media Usage & Emotional Well-Being")
st.caption("Multi-class ML classifier predicting dominant emotional state from daily social media telemetry.")

model, encoder = load_artifacts()

if model is None or encoder is None:
    st.error(
        f"Model files not found. Make sure `{MODEL_PATH}` and `{ENCODER_PATH}` "
        "are in the same directory as `app.py`."
    )
    st.stop()

st.divider()

# --- Main Layout ---
left_col, right_col = st.columns([1, 1.2], gap="large")

with left_col:
    st.subheader("User Profile & Daily Activity")
    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", min_value=13, max_value=80, value=24, step=1)
        gender = c2.selectbox("Gender", GENDERS)

        platform = st.selectbox("Primary Platform", PLATFORMS)

        usage_mins = st.slider(
            "Daily Usage Time (minutes)", min_value=5, max_value=480, value=120, step=5
        )

        c3, c4 = st.columns(2)
        posts = c3.number_input("Posts Per Day", min_value=0, max_value=50, value=3, step=1)
        messages = c4.number_input("Messages Sent Per Day", min_value=0, max_value=300, value=25, step=1)

        c5, c6 = st.columns(2)
        likes = c5.number_input("Likes Received Per Day", min_value=0, max_value=1000, value=65, step=1)
        comments = c6.number_input("Comments Received Per Day", min_value=0, max_value=500, value=18, step=1)

        submitted = st.form_submit_button("Predict Dominant Emotion", type="primary", use_container_width=True)

with right_col:
    st.subheader("Prediction & Behavioural Breakdown")

    input_df = build_feature_dataframe(
        age, gender, platform, usage_mins, posts, likes, comments, messages
    )

    if submitted:
        pred_idx = model.predict(input_df)[0]
        pred_probs = model.predict_proba(input_df)[0]
        pred_label = encoder.inverse_transform([pred_idx])[0]
        confidence = float(np.max(pred_probs) * 100)

        meta = EMOTION_META.get(pred_label, {"emoji": "🔍", "color": "#37474F", "note": ""})

        # Result Banner
        st.markdown(
            f"""
            <div style="padding: 1.2rem; border-radius: 10px; border-left: 6px solid {meta['color']}; background-color: rgba(128,128,128,0.1);">
                <h2 style="margin: 0;">{meta['emoji']} {pred_label}</h2>
                <p style="margin: 0.3rem 0 0 0; font-size: 1.05rem;"><strong>Confidence:</strong> {confidence:.2f}%</p>
                <p style="margin: 0.4rem 0 0 0; opacity: 0.85;">{meta['note']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("#### Class Probability Distribution")
        prob_df = pd.DataFrame({
            "Emotion": encoder.classes_,
            "Probability (%)": np.round(pred_probs * 100, 2)
        }).sort_values(by="Probability (%)", ascending=False)

        for _, row in prob_df.iterrows():
            emo = row["Emotion"]
            pct = row["Probability (%)"]
            emoji = EMOTION_META.get(emo, {}).get("emoji", "")
            st.write(f"{emoji} **{emo}** — {pct:.2f}%")
            st.progress(min(max(pct / 100.0, 0.0), 1.0))

        st.markdown("#### Engineered Behavioural Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Engagement", int(input_df["Total_Engagement"].iloc[0]))
        m2.metric("Engagement / Post", f"{input_df['Engagement_Per_Post'].iloc[0]:.1f}")
        m3.metric("Likes / Min", f"{input_df['Likes_Per_Minute'].iloc[0]:.2f}")
        m4.metric("Messages / Min", f"{input_df['Messages_Per_Minute'].iloc[0]:.2f}")
    else:
        st.info("Adjust the user activity sliders on the left and click **Predict Dominant Emotion** to run inference.")

st.divider()
st.caption(
    "Disclaimer: This tool is a data science capstone prototype trained on synthetic/survey behavioural data. "
    "It illustrates statistical correlations and is not a clinical or psychological diagnostic instrument."
)