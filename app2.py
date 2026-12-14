import streamlit as st
import pandas as pd
import numpy as np
import joblib
import kagglehub
import os

# Download FER Emotion Detection Dataset
path = kagglehub.dataset_download("ananthu017/emotion-detection-fer")

st.success("Dataset downloaded successfully!")

st.write("Dataset location:", path)

# Display dataset files
st.write("Files available:", os.listdir(path))

# --- Page Configuration ---
st.set_page_config(
    page_title="Social Media & Emotional Well-Being",
    page_icon="🧠",
    layout="wide"
)

# --- Constants ---
MODEL_PATH = "best_emotion_classifier.joblib"
ENCODER_PATH = "emotion_label_encoder.joblib"

NUMERIC_COLS = [
    "Age",
    "Daily_Usage_Time (minutes)",
    "Posts_Per_Day",
    "Likes_Received_Per_Day",
    "Comments_Received_Per_Day",
    "Messages_Sent_Per_Day"
]
CATEGORICAL_COLS = ["Gender", "Platform"]
ENGINEERED_COLS = ["Total_Engagement", "Engagement_Per_Post", "Likes_Per_Minute", "Messages_Per_Minute"]
TARGET_COL = "Dominant_Emotion"
VALID_EMOTIONS = {"Happiness", "Sadness", "Anger", "Anxiety", "Boredom", "Neutral"}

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
    return joblib.load(MODEL_PATH), joblib.load(ENCODER_PATH)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Total_Engagement"] = df["Likes_Received_Per_Day"] + df["Comments_Received_Per_Day"]
    df["Engagement_Per_Post"] = df["Total_Engagement"] / (df["Posts_Per_Day"] + 1)
    df["Likes_Per_Minute"] = df["Likes_Received_Per_Day"] / (df["Daily_Usage_Time (minutes)"] + 1)
    df["Messages_Per_Minute"] = df["Messages_Sent_Per_Day"] / (df["Daily_Usage_Time (minutes)"] + 1)
    return df


def prepare_batch_dataframe(raw_df: pd.DataFrame):
    df = raw_df.copy()
    df.columns = [c.strip() for c in df.columns]

    required_cols = NUMERIC_COLS + CATEGORICAL_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        return None, missing_cols, 0

    initial_rows = len(df)

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.strip()

    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()

    df.dropna(subset=required_cols, inplace=True)
    df = engineer_features(df).reset_index(drop=True)

    dropped_rows = initial_rows - len(df)
    return df, [], dropped_rows


def get_sample_template_csv() -> bytes:
    sample = pd.DataFrame([
        {"Age": 24, "Gender": "Female", "Platform": "Instagram", "Daily_Usage_Time (minutes)": 150,
         "Posts_Per_Day": 4, "Likes_Received_Per_Day": 85, "Comments_Received_Per_Day": 22, "Messages_Sent_Per_Day": 30},
        {"Age": 31, "Gender": "Male", "Platform": "Twitter", "Daily_Usage_Time (minutes)": 90,
         "Posts_Per_Day": 2, "Likes_Received_Per_Day": 30, "Comments_Received_Per_Day": 10, "Messages_Sent_Per_Day": 15},
        {"Age": 21, "Gender": "Non-binary", "Platform": "Snapchat", "Daily_Usage_Time (minutes)": 180,
         "Posts_Per_Day": 6, "Likes_Received_Per_Day": 110, "Comments_Received_Per_Day": 35, "Messages_Sent_Per_Day": 60},
    ])
    return sample.to_csv(index=False).encode("utf-8")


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

# --- Navigation Tabs ---
tab_single, tab_batch = st.tabs(["👤 Single User Prediction", "📂 Batch CSV Upload & Evaluation"])

# ==========================================
# TAB 1: SINGLE USER PREDICTION
# ==========================================
with tab_single:
    left_col, right_col = st.columns([1, 1.2], gap="large")

    with left_col:
        st.subheader("User Profile & Daily Activity")
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            age = c1.number_input("Age", min_value=13, max_value=80, value=24, step=1)
            gender = c2.selectbox("Gender", GENDERS)

            platform = st.selectbox("Primary Platform", PLATFORMS)
            usage_mins = st.slider("Daily Usage Time (minutes)", min_value=5, max_value=480, value=120, step=5)

            c3, c4 = st.columns(2)
            posts = c3.number_input("Posts Per Day", min_value=0, max_value=50, value=3, step=1)
            messages = c4.number_input("Messages Sent Per Day", min_value=0, max_value=300, value=25, step=1)

            c5, c6 = st.columns(2)
            likes = c5.number_input("Likes Received Per Day", min_value=0, max_value=1000, value=65, step=1)
            comments = c6.number_input("Comments Received Per Day", min_value=0, max_value=500, value=18, step=1)

            submitted = st.form_submit_button("Predict Dominant Emotion", type="primary", use_container_width=True)

    with right_col:
        st.subheader("Prediction & Behavioural Breakdown")

        input_df = engineer_features(pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Platform": platform,
            "Daily_Usage_Time (minutes)": usage_mins,
            "Posts_Per_Day": posts,
            "Likes_Received_Per_Day": likes,
            "Comments_Received_Per_Day": comments,
            "Messages_Sent_Per_Day": messages,
        }]))

        if submitted:
            feature_cols = NUMERIC_COLS + ENGINEERED_COLS + CATEGORICAL_COLS
            pred_idx = model.predict(input_df[feature_cols])[0]
            pred_probs = model.predict_proba(input_df[feature_cols])[0]
            pred_label = encoder.inverse_transform([pred_idx])[0]
            confidence = float(np.max(pred_probs) * 100)

            meta = EMOTION_META.get(pred_label, {"emoji": "🔍", "color": "#37474F", "note": ""})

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

# ==========================================
# TAB 2: BATCH CSV UPLOAD & EVALUATION
# ==========================================
with tab_batch:
    st.subheader("Upload a CSV File (e.g., Kaggle `test.csv` or `val.csv`)")
    st.write(
        "Upload a dataset with user activity columns to generate batch predictions. "
        "If a `Dominant_Emotion` column is included, the app will automatically evaluate model Accuracy, Macro F1-Score, and the Confusion Matrix."
    )

    col_up, col_tpl = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    with col_tpl:
        st.write("")
        st.write("")
        st.download_button(
            label="📥 Download Sample CSV",
            data=get_sample_template_csv(),
            file_name="sample_social_media_input.csv",
            mime="text/csv",
            use_container_width=True
        )

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file, on_bad_lines="skip")
        except Exception as e:
            st.error(f"Could not read CSV file: {e}")
            st.stop()

        clean_df, missing_cols, dropped_rows = prepare_batch_dataframe(raw_df)

        if missing_cols:
            st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
            st.stop()

        if len(clean_df) == 0:
            st.warning("No valid rows remained after cleaning corrupted/missing numeric entries.")
            st.stop()

        if dropped_rows > 0:
            st.info(f"Cleaned dataset: skipped {dropped_rows} malformed/incomplete row(s). Processing {len(clean_df)} valid rows.")

        # Run batch inference
        feature_cols = NUMERIC_COLS + ENGINEERED_COLS + CATEGORICAL_COLS
        pred_indices = model.predict(clean_df[feature_cols])
        pred_probs = model.predict_proba(clean_df[feature_cols])

        clean_df["Predicted_Emotion"] = encoder.inverse_transform(pred_indices)
        clean_df["Confidence (%)"] = np.round(np.max(pred_probs, axis=1) * 100, 2)

        # Summary KPIs
        top_emotion = clean_df["Predicted_Emotion"].value_counts().idxmax()
        avg_conf = clean_df["Confidence (%)"].mean()

        k1, k2, k3 = st.columns(3)
        k1.metric("Rows Processed", len(clean_df))
        k2.metric("Most Predicted Emotion", f"{EMOTION_META.get(top_emotion, {}).get('emoji', '')} {top_emotion}")
        k3.metric("Average Confidence", f"{avg_conf:.2f}%")

        # Ground-truth evaluation if Dominant_Emotion is present
        if TARGET_COL in clean_df.columns:
            eval_df = clean_df[clean_df[TARGET_COL].isin(VALID_EMOTIONS)]
            if len(eval_df) > 0:
                st.divider()
                st.markdown("### Ground-Truth Evaluation Metrics")

                y_true = eval_df[TARGET_COL]
                y_pred = eval_df["Predicted_Emotion"]
                acc = accuracy_score(y_true, y_pred)
                macro_f1 = f1_score(y_true, y_pred, average="macro")

                e1, e2, e3 = st.columns(3)
                e1.metric("Evaluated Rows", len(eval_df))
                e2.metric("Accuracy", f"{acc * 100:.2f}%")
                e3.metric("Macro F1-Score", f"{macro_f1:.4f}")

                st.markdown("#### Confusion Matrix (Rows: Actual, Columns: Predicted)")
                labels = list(encoder.classes_)
                cm = confusion_matrix(y_true, y_pred, labels=labels)
                cm_df = pd.DataFrame(cm, index=labels, columns=labels)
                st.dataframe(cm_df, use_container_width=True)

        st.divider()
        chart_col, table_col = st.columns([1, 1.5], gap="large")

        with chart_col:
            st.markdown("#### Predicted Emotion Distribution")
            dist_df = clean_df["Predicted_Emotion"].value_counts().rename_axis("Emotion").to_frame("Count")
            st.bar_chart(dist_df)

        with table_col:
            st.markdown("#### Predictions Preview")
            display_cols = [c for c in ["User_ID", "Age", "Gender", "Platform", TARGET_COL, "Predicted_Emotion", "Confidence (%)"] if c in clean_df.columns]
            st.dataframe(clean_df[display_cols].head(50), use_container_width=True)

        # Download full predictions
        csv_output = clean_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Full Predictions CSV",
            data=csv_output,
            file_name="emotion_predictions.csv",
            mime="text/csv",
            type="primary"
        )

st.divider()
st.caption(
    "Disclaimer: This tool is a data science capstone prototype trained on synthetic/survey behavioural data. "
    "It illustrates statistical correlations and is not a clinical or psychological diagnostic instrument."
)
