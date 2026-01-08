# =========================================
# dashboard/app.py
# =========================================

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os
import sys

# -------------------------------------------------
# FIX PYTHON PATH
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import project_config as config


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Explainable Academic Risk Dashboard",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Explainable Academic Risk Assessment")
st.caption("Decision-support system using Explainable AI (SHAP)")


# -------------------------------------------------
# RISK BADGE
# -------------------------------------------------
def render_risk_badge(label):
    colors = {
        "HIGH": "#d9534f",
        "MEDIUM": "#f0ad4e",
        "LOW": "#5cb85c"
    }
    st.markdown(
        f"<span style='color:white; background:{colors[label]}; "
        f"padding:6px 14px; border-radius:20px; font-weight:600;'>"
        f"{label} RISK</span>",
        unsafe_allow_html=True
    )


# -------------------------------------------------
# LOAD MODEL + DATA
# -------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(config.MODEL_OUTPUT_DIR, "random_forest.joblib"))
    data = joblib.load(config.PROCESSED_DATA_PATH)
    explainer = shap.TreeExplainer(model)
    return model, data, explainer


model, data, explainer = load_artifacts()

X_test = data["X_test"]
label_encoder = data["label_encoder"]
preprocessor = data["preprocessor"]


# -------------------------------------------------
# FEATURE NAMES (FROM PREPROCESSOR — SAFE)
# -------------------------------------------------
def get_feature_names(preprocessor):
    cat_features = preprocessor.transformers_[0][2]
    ohe = preprocessor.transformers_[0][1]
    num_features = preprocessor.transformers_[1][2]

    encoded_cat = list(ohe.get_feature_names_out(cat_features))
    return encoded_cat + list(num_features)


FEATURE_NAMES = get_feature_names(preprocessor)


# -------------------------------------------------
# DEFAULT ROW FOR MANUAL INPUT
# -------------------------------------------------
@st.cache_resource
def build_default_row():
    df = pd.read_csv(config.TRAIN_DATA_PATH)

    if "risk" in df.columns:
        df = df.drop(columns=["risk"])

    defaults = {}
    for col in df.columns:
        if df[col].dtype == "object":
            defaults[col] = df[col].mode()[0]
        else:
            defaults[col] = df[col].mean()

    return defaults


DEFAULT_ROW = build_default_row()


# -------------------------------------------------
# MODE SELECTION
# -------------------------------------------------
mode = st.sidebar.radio(
    "Choose Input Mode",
    ["Explore Dataset", "Manual Student Input"]
)


# -------------------------------------------------
# INPUT HANDLING
# -------------------------------------------------
if mode == "Explore Dataset":
    student_idx = st.sidebar.slider(
        "Select student index",
        0,
        X_test.shape[0] - 1,
        0
    )

    X_input = X_test[student_idx].reshape(1, -1)
    source = "Dataset Student"

    test_df = pd.read_csv(config.TEST_DATA_PATH)
    row = test_df.iloc[student_idx]

    studytime_level = row["studytime"]
    absences_val = row["absences"]
    past_mark = row["G2"]
    failures_val = row["failures"]

else:
    st.sidebar.subheader("✍️ Student Inputs")

    study_hours = st.sidebar.slider("Study Hours / Day", 0.5, 6.0, 2.0, 0.5)
    sleep_hours = st.sidebar.slider("Sleep Hours / Day", 4.0, 9.0, 6.0, 0.5)
    past_mark = st.sidebar.slider("Previous Exam Mark (G2)", 0, 20, 10)

    row = DEFAULT_ROW.copy()

    row["studytime"] = min(int(study_hours // 2) + 1, 4)
    row["absences"] = max(0, int(8 - sleep_hours))
    row["G2"] = past_mark
    row["G3"] = past_mark  # required by preprocessor

    input_df = pd.DataFrame([row])
    X_input = preprocessor.transform(input_df)
    source = "Manual Input"


# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
pred_class = model.predict(X_input)[0]
pred_label = label_encoder.inverse_transform([pred_class])[0]
confidence = float(np.max(model.predict_proba(X_input)) * 100)


# -------------------------------------------------
# SUMMARY
# -------------------------------------------------
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Predicted Risk")
    render_risk_badge(pred_label)

with c2:
    st.subheader("Confidence")
    st.metric("", f"{confidence:.1f}%")

with c3:
    st.subheader("Input Source")
    st.metric("", source)


# -------------------------------------------------
# STUDENT SNAPSHOT
# -------------------------------------------------
st.markdown("---")
st.subheader("📊 Student Snapshot")

if mode == "Manual Student Input":
    a, b, c = st.columns(3)
    a.metric("Study Hours / Day", study_hours)
    b.metric("Sleep Hours / Day", sleep_hours)
    c.metric("Past Mark (G2)", past_mark)
else:
    a, b, c, d = st.columns(4)
    a.metric("Study Time Level (1–4)", studytime_level)
    b.metric("Absences", absences_val)
    c.metric("Past Mark (G2)", past_mark)
    d.metric("Failures", failures_val)


# -------------------------------------------------
# SUGGESTIONS
# -------------------------------------------------
st.markdown("---")
st.subheader("💡 Suggestions to Improve")

suggestions = []

if mode == "Manual Student Input":
    if study_hours < 3:
        suggestions.append("📘 Increase daily study time to at least 3–4 hours.")
    if sleep_hours < 7:
        suggestions.append("😴 Improve sleep routine (7–8 hours recommended).")
    if past_mark < 12:
        suggestions.append("📝 Focus on core subjects and weekly revision tests.")

if not suggestions:
    suggestions.append("✅ Current habits are supportive. Maintain consistency.")

for s in suggestions:
    st.write(s)


# -------------------------------------------------
# LOCAL SHAP (ROBUST — NO INDEX ERRORS)
# -------------------------------------------------
st.markdown("---")
st.subheader("🧠 Why this prediction? (Local Explanation)")

shap_values = explainer(X_input)

# Select explanation for predicted class
local_exp = shap.Explanation(
    values=shap_values.values[0, :, pred_class],
    base_values=shap_values.base_values[0, pred_class],
    data=X_input[0],
    feature_names=FEATURE_NAMES
)

fig_local = plt.figure(figsize=(10, 5))
shap.plots.bar(local_exp, show=False)
st.pyplot(fig_local)
plt.close()


# -------------------------------------------------
# GLOBAL SHAP (MODEL-LEVEL)
# -------------------------------------------------
st.markdown("---")
st.subheader("🌍 Global Feature Importance (Model-Level)")

shap_global = explainer(X_test)

fig_global = plt.figure(figsize=(10, 6))
shap.plots.bar(shap_global[:, :, pred_class], show=False)
st.pyplot(fig_global)
plt.close()


# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption(
    "⚠️ This system provides decision support only. "
    "Predictions reflect learned correlations, not causation."
)
