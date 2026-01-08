# =========================================
# dashboard/app.py
# Explainable Academic Risk Assessment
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
# PATH FIX
# -------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src import project_config as config

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Explainable Academic Risk Assessment",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Explainable Academic Risk Assessment System")
st.caption("Explainable AI for academic risk analysis and decision support")

# -------------------------------------------------
# RISK BADGE
# -------------------------------------------------
def risk_badge(label):
    colors = {"HIGH": "#d9534f", "MEDIUM": "#f0ad4e", "LOW": "#5cb85c"}
    st.markdown(
        f"<span style='background:{colors[label]};color:white;"
        f"padding:6px 14px;border-radius:18px;font-weight:600;'>"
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

TEST_DF = pd.read_csv(config.TEST_DATA_PATH)

# -------------------------------------------------
# FEATURE NAMES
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
def default_row():
    df = pd.read_csv(config.TRAIN_DATA_PATH)
    if "risk" in df.columns:
        df = df.drop(columns=["risk"])
    return {
        col: (df[col].mode()[0] if df[col].dtype == "object" else df[col].mean())
        for col in df.columns
    }

BASE_ROW = default_row()

# -------------------------------------------------
# MODE SELECTION
# -------------------------------------------------
mode = st.sidebar.radio(
    "Input Mode",
    ["Explore Dataset", "Manual Student Input"]
)

# -------------------------------------------------
# INPUT HANDLING
# -------------------------------------------------
if mode == "Explore Dataset":
    idx = st.sidebar.slider("Student Index", 0, len(TEST_DF) - 1, 0)
    r = TEST_DF.iloc[idx]
    X_input = X_test[idx].reshape(1, -1)
    source = "Dataset"

    snapshot = {
        "Study Time Level (1–4)": int(r["studytime"]),
        "Absences": int(r["absences"]),
        "Previous Mark (G2)": int(r["G2"]),
        "Failures": int(r["failures"])
    }

else:
    study = st.sidebar.slider("Study Hours / Day", 0.5, 6.0, 2.0, 0.5)
    sleep = st.sidebar.slider("Sleep Hours / Day", 4.0, 9.0, 6.0, 0.5)
    past = st.sidebar.slider("Previous Mark (G2)", 0, 20, 10)

    row = BASE_ROW.copy()
    row["studytime"] = min(int(study // 2) + 1, 4)
    row["absences"] = max(0, int(8 - sleep))
    row["G2"] = past
    row["G3"] = past

    X_input = preprocessor.transform(pd.DataFrame([row]))
    source = "Manual Input"

    snapshot = {
        "Study Hours / Day": study,
        "Sleep Hours / Day": sleep,
        "Previous Mark (G2)": past
    }

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
pred_class = model.predict(X_input)[0]
pred_label = label_encoder.inverse_transform([pred_class])[0]
confidence = np.max(model.predict_proba(X_input)) * 100

# -------------------------------------------------
# SUMMARY
# -------------------------------------------------
c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Predicted Risk")
    risk_badge(pred_label)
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
for k, v in snapshot.items():
    st.write(f"**{k}:** {v}")

# -------------------------------------------------
# SUGGESTIONS (ONLY MANUAL MODE)
# -------------------------------------------------
suggestion_container = st.empty()

if mode == "Manual Student Input":
    with suggestion_container.container():
        st.markdown("---")
        st.subheader("💡 Actionable Suggestions")

        suggestions = []

        if study < 3:
            suggestions.append("Increase daily study time to at least 3–4 hours.")
        if sleep < 7:
            suggestions.append("Improve sleep routine to 7–8 hours per night.")
        if past < 12:
            suggestions.append("Focus on weak subjects with structured weekly revision.")

        if not suggestions:
            suggestions.append("Current habits are supportive. Maintain consistency.")

        for s in suggestions:
            st.write(f"• {s}")
else:
    suggestion_container.empty()

# -------------------------------------------------
# SHAP EXPLANATION
# -------------------------------------------------
st.markdown("---")
st.subheader("🧠 Model Explanation (Local – SHAP)")

exp = explainer(X_input)
local_exp = shap.Explanation(
    values=exp.values[0, :, pred_class],
    base_values=exp.base_values[0, pred_class],
    data=X_input[0],
    feature_names=FEATURE_NAMES
)

fig = plt.figure(figsize=(10, 5))
shap.plots.bar(local_exp, show=False)
st.pyplot(fig)
plt.close()

# -------------------------------------------------
# GLOBAL SHAP
# -------------------------------------------------
st.markdown("---")
st.subheader("🌍 Global Feature Importance (Model-Level)")

fig2 = plt.figure(figsize=(10, 6))
shap.plots.bar(explainer(X_test)[:, :, pred_class], show=False)
st.pyplot(fig2)
plt.close()

# -------------------------------------------------
# DOWNLOADABLE REPORT (MANUAL MODE ONLY)
# -------------------------------------------------
if mode == "Manual Student Input":
    st.markdown("---")
    st.subheader("📥 Download Explanation Report")

    report = f"""
Explainable Academic Risk Assessment Report
===========================================

Inputs:
- Study Hours / Day: {study}
- Sleep Hours / Day: {sleep}
- Previous Mark (G2): {past}

Prediction:
- Risk Level: {pred_label}
- Confidence: {confidence:.2f} %

Suggestions:
""" + "\n".join([f"- {s}" for s in suggestions]) + """

Disclaimer:
This report is generated using an Explainable AI model.
It is intended for decision support and academic guidance,
not as a deterministic or punitive evaluation.
"""

    st.download_button(
        label="Download Report (.txt)",
        data=report,
        file_name="academic_risk_report.txt",
        mime="text/plain"
    )

# -------------------------------------------------
# HOW TO IMPROVE SIMULATOR (MANUAL MODE)
# -------------------------------------------------
if mode == "Manual Student Input":
    st.markdown("---")
    st.subheader("🧪 How to Improve – What-If Simulator")

    sim_study = st.slider("Simulated Study Hours / Day", 0.5, 6.0, study, 0.5)
    sim_sleep = st.slider("Simulated Sleep Hours / Day", 4.0, 9.0, sleep, 0.5)
    sim_past  = st.slider("Simulated Previous Mark (G2)", 0, 20, past)

    sim_row = BASE_ROW.copy()
    sim_row["studytime"] = min(int(sim_study // 2) + 1, 4)
    sim_row["absences"] = max(0, int(8 - sim_sleep))
    sim_row["G2"] = sim_past
    sim_row["G3"] = sim_past

    X_sim = preprocessor.transform(pd.DataFrame([sim_row]))
    sim_pred = model.predict(X_sim)[0]
    sim_label = label_encoder.inverse_transform([sim_pred])[0]
    sim_conf  = np.max(model.predict_proba(X_sim)) * 100

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original**")
        st.write(pred_label, f"({confidence:.1f}%)")
    with col2:
        st.markdown("**After Simulation**")
        st.write(sim_label, f"({sim_conf:.1f}%)")

# -------------------------------------------------
# GKS-STYLE ACADEMIC JUSTIFICATION
# -------------------------------------------------
st.markdown("---")
st.subheader("📘 Academic Justification")

st.write(
    """
This system is designed as a **decision-support tool**, not as an automated
judgment mechanism. The model estimates academic risk using historical patterns
and provides **transparent explanations** via SHAP (SHapley Additive Explanations).

Key academic principles followed:
- **Explainability**: Every prediction is accompanied by feature-level contributions.
- **Fairness & Ethics**: No irreversible decisions are made by the system.
- **Human-in-the-Loop**: Suggestions are generated only from user-provided,
  controllable inputs.
- **Counterfactual Reasoning**: Users can simulate behavioral improvements
  and observe potential outcome changes.

Such an approach aligns with modern research in **Explainable Artificial Intelligence (XAI)**
and responsible AI practices, making it suitable for educational decision support
and academic research contexts.
"""
)

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption("⚠️ This system supports academic guidance and research. It does not replace human judgment.")
