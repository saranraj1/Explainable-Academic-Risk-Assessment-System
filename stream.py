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

from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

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
    colors = {"HIGH": "#d9534f", "MEDIUM": "#f0ad4e", "LOW": "#5cb85c"}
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
# FEATURE NAMES (SAFE)
# -------------------------------------------------
def get_feature_names(preprocessor):
    cat = preprocessor.transformers_[0][2]
    ohe = preprocessor.transformers_[0][1]
    num = preprocessor.transformers_[1][2]
    return list(ohe.get_feature_names_out(cat)) + list(num)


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
# PDF REPORT GENERATOR
# -------------------------------------------------
def generate_pdf_report(
    filepath,
    mode,
    risk_label,
    confidence,
    snapshot,
    suggestions,
    shap_values,
    feature_names
):
    c = canvas.Canvas(filepath, pagesize=A4)
    width, height = A4
    y = height - 1 * inch

    def draw(text, step=14):
        nonlocal y
        c.drawString(1 * inch, y, text)
        y -= step

    draw("Explainable Academic Risk Assessment Report", 24)
    draw("-" * 90, 16)

    draw(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    draw(f"Input Mode: {mode}")
    draw("")

    draw("Prediction Summary", 18)
    draw(f"Predicted Risk Level: {risk_label}")
    draw(f"Model Confidence: {confidence:.2f}%")
    draw("")

    draw("Student Snapshot", 18)
    for k, v in snapshot.items():
        draw(f"{k}: {v}")
    draw("")

    draw("Suggestions to Improve", 18)
    for s in suggestions:
        draw(f"- {s}")
    draw("")

    draw("Top Contributing Factors (Local SHAP)", 18)
    pairs = sorted(
        zip(feature_names, shap_values),
        key=lambda x: abs(x[1]),
        reverse=True
    )
    for f, v in pairs[:5]:
        draw(f"{f}: {v:.4f}")

    draw("")
    draw("Disclaimer", 18)
    draw(
        "This report provides decision support only. "
        "Predictions are based on learned correlations, not causation."
    )

    c.showPage()
    c.save()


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
    idx = st.sidebar.slider("Select student index", 0, X_test.shape[0] - 1, 0)
    X_input = X_test[idx].reshape(1, -1)
    source = "Dataset Student"

    test_df = pd.read_csv(config.TEST_DATA_PATH)
    row = test_df.iloc[idx]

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
    row["G3"] = past_mark

    X_input = preprocessor.transform(pd.DataFrame([row]))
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
# SNAPSHOT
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
        suggestions.append("Increase daily study time to 3–4 hours.")
    if sleep_hours < 7:
        suggestions.append("Improve sleep routine (7–8 hours recommended).")
    if past_mark < 12:
        suggestions.append("Focus on core subjects and regular mock tests.")

if not suggestions:
    suggestions.append("Current habits are supportive. Maintain consistency.")

for s in suggestions:
    st.write(f"• {s}")


# -------------------------------------------------
# LOCAL SHAP (ROBUST)
# -------------------------------------------------
st.markdown("---")
st.subheader("🧠 Why this prediction? (Local Explanation)")

shap_values = explainer(X_input)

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

shap_values_for_report = local_exp.values


# -------------------------------------------------
# GLOBAL SHAP
# -------------------------------------------------
st.markdown("---")
st.subheader("🌍 Global Feature Importance (Model-Level)")

fig_global = plt.figure(figsize=(10, 6))
shap.plots.bar(explainer(X_test)[:, :, pred_class], show=False)
st.pyplot(fig_global)
plt.close()


# -------------------------------------------------
# DOWNLOAD REPORT (SESSION-STATE SAFE)
# -------------------------------------------------
st.markdown("---")
st.subheader("📄 Download Explanation Report")

if "report_ready" not in st.session_state:
    st.session_state.report_ready = False

if mode == "Manual Student Input":
    snapshot = {
        "Study Hours / Day": study_hours,
        "Sleep Hours / Day": sleep_hours,
        "Past Mark (G2)": past_mark
    }
else:
    snapshot = {
        "Study Time Level": studytime_level,
        "Absences": absences_val,
        "Past Mark (G2)": past_mark,
        "Failures": failures_val
    }

report_path = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "explanations",
    "student_explanation_report.pdf"
)
os.makedirs(os.path.dirname(report_path), exist_ok=True)

if st.button("📝 Generate Explanation Report"):
    generate_pdf_report(
        report_path,
        mode,
        pred_label,
        confidence,
        snapshot,
        suggestions,
        shap_values_for_report,
        FEATURE_NAMES
    )
    st.session_state.report_ready = True
    st.success("Report generated successfully!")

if st.session_state.report_ready and os.path.exists(report_path):
    with open(report_path, "rb") as f:
        st.download_button(
            label="⬇️ Download PDF Report",
            data=f,
            file_name="student_explanation_report.pdf",
            mime="application/pdf"
        )


# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption(
    "⚠️ This system provides decision support only. "
    "Predictions are based on learned correlations, not causal guarantees."
)
