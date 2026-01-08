# =========================================
# train.py
# =========================================

import os
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from src import project_config as config
from src.models import get_model


def load_preprocessed_data():
    """
    Load preprocessed data artifact.
    """
    data = joblib.load(config.PROCESSED_DATA_PATH)
    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
    )


def train_and_evaluate():
    print("📦 Loading preprocessed data...")
    X_train, y_train, X_val, y_val = load_preprocessed_data()

    os.makedirs(config.MODEL_OUTPUT_DIR, exist_ok=True)

    results = {}

    for model_name in config.MODELS_TO_TRAIN:
        print(f"\n🚀 Training model: {model_name}")

        model = get_model(model_name)

        model.fit(X_train, y_train)

        y_val_pred = model.predict(X_val)

        acc = accuracy_score(y_val, y_val_pred)
        report = classification_report(y_val, y_val_pred, output_dict=True)

        results[model_name] = {
            "accuracy": acc,
            "report": report
        }

        model_path = os.path.join(
            config.MODEL_OUTPUT_DIR,
            f"{model_name}.joblib"
        )

        joblib.dump(model, model_path)

        print(f"✅ {model_name} accuracy: {acc:.4f}")
        print(f"💾 Saved model to: {model_path}")

    print("\n🎯 Training complete.")
    return results


if __name__ == "__main__":
    train_and_evaluate()
