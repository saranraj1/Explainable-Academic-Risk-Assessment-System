# =========================================
# evaluate.py
# =========================================

import os
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src import project_config as config


def load_test_data():
    data = joblib.load(config.PROCESSED_DATA_PATH)
    return (
        data["X_test"],
        data["y_test"],
        data["label_encoder"]
    )


def evaluate_model(model_name, X_test, y_test, label_encoder):
    model_path = os.path.join(
        config.MODEL_OUTPUT_DIR,
        f"{model_name}.joblib"
    )

    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_name}")
        return

    model = joblib.load(model_path)

    y_pred = model.predict(X_test)

    print(f"\n📊 Evaluation results for: {model_name}")

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")

    # Decode labels for readability
    y_test_decoded = label_encoder.inverse_transform(y_test)
    y_pred_decoded = label_encoder.inverse_transform(y_pred)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test_decoded,
            y_pred_decoded,
            target_names=config.RISK_LABELS
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test_decoded,
            y_pred_decoded,
            labels=config.RISK_LABELS
        )
    )


def main():
    print("📦 Loading test data...")
    X_test, y_test, label_encoder = load_test_data()

    for model_name in config.MODELS_TO_TRAIN:
        evaluate_model(
            model_name,
            X_test,
            y_test,
            label_encoder
        )

    print("\n🎯 Evaluation complete.")


if __name__ == "__main__":
    main()
