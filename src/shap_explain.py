# =========================================
# shap_explain.py
# =========================================

import os
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt

from src import project_config as config


# -------------------------
# LOAD ARTIFACTS
# -------------------------
def load_artifacts(model_name="random_forest"):
    model_path = os.path.join(
        config.MODEL_OUTPUT_DIR,
        f"{model_name}.joblib"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = joblib.load(model_path)
    data = joblib.load(config.PROCESSED_DATA_PATH)

    return (
        model,
        data["X_train"],
        data["X_test"],
        data["y_test"],
        data["preprocessor"],
        data["label_encoder"],
    )


# -------------------------
# FEATURE NAMES
# -------------------------
def get_feature_names(preprocessor):
    cat_features = preprocessor.transformers_[0][2]
    ohe = preprocessor.transformers_[0][1]
    encoded_cat = ohe.get_feature_names_out(cat_features).tolist()

    num_features = preprocessor.transformers_[1][2]

    return encoded_cat + num_features


# -------------------------
# SHAP EXPLANATION
# -------------------------
def run_shap_explanation(model_name="random_forest"):
    print(f"🧠 Running SHAP explainability for model: {model_name}")

    (
        model,
        X_train,
        X_test,
        y_test,
        preprocessor,
        label_encoder,
    ) = load_artifacts(model_name)

    feature_names = get_feature_names(preprocessor)

    # -------------------------
    # SHAP EXPLAINER
    # -------------------------
    print("⚙️ Initializing SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)

    print("🧪 Computing SHAP values...")
    shap_values = explainer.shap_values(X_test)

    os.makedirs(config.EXPLANATION_OUTPUT_DIR, exist_ok=True)

    # -------------------------
    # GLOBAL EXPLANATION
    # -------------------------
    print("📊 Generating GLOBAL SHAP summary plot...")

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        show=False
    )

    global_path = os.path.join(
        config.EXPLANATION_OUTPUT_DIR,
        "shap_global_summary.png"
    )
    plt.savefig(global_path, bbox_inches="tight")
    plt.close()

    print(f"✅ Global SHAP plot saved to: {global_path}")

    # -------------------------
    # LOCAL EXPLANATION (BAR PLOT - STABLE)
    # -------------------------
    print("🔍 Generating LOCAL explanation for one student...")

    sample_idx = 0  # change this index anytime

    sample = X_test[sample_idx].reshape(1, -1)
    predicted_class = model.predict(sample)[0]
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]

    print(f"🎯 Model prediction for sample {sample_idx}: {predicted_label}")

    # Select SHAP values for predicted class
    local_shap_values = shap_values[predicted_class][sample_idx]

    plt.figure(figsize=(10, 6))
    shap.bar_plot(
        local_shap_values,
        feature_names=feature_names,
        max_display=15,
        show=False
    )

    local_path = os.path.join(
        config.EXPLANATION_OUTPUT_DIR,
        f"shap_local_sample_{sample_idx}.png"
    )
    plt.savefig(local_path, bbox_inches="tight")
    plt.close()

    print(f"✅ Local SHAP plot saved to: {local_path}")

    print("\n🎯 SHAP explainability complete.")


if __name__ == "__main__":
    run_shap_explanation()
