# =========================================
# ablation.py
# =========================================

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src import project_config as config
from src.models import get_model


def load_preprocessed_data():
    data = joblib.load(config.PROCESSED_DATA_PATH)
    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["preprocessor"],
    )


def get_feature_names(preprocessor):
    """
    Get feature names after preprocessing (OHE + numerical).
    """
    cat_features = preprocessor.transformers_[0][2]
    ohe = preprocessor.transformers_[0][1]
    encoded_cat = ohe.get_feature_names_out(cat_features).tolist()

    num_features = preprocessor.transformers_[1][2]

    return encoded_cat + num_features


def get_keep_indices(all_features, remove_features):
    """
    Decide which feature indices to keep after ablation.
    """
    keep_indices = [
        i for i, f in enumerate(all_features)
        if not any(rf in f for rf in remove_features)
    ]
    return keep_indices


def run_ablation(model_name="random_forest"):
    print(f"🧪 Running ablation study with model: {model_name}")

    X_train, y_train, X_val, y_val, preprocessor = load_preprocessed_data()

    all_features = get_feature_names(preprocessor)

    # -----------------
    # BASELINE
    # -----------------
    base_model = get_model(model_name)
    base_model.fit(X_train, y_train)

    y_val_pred_base = base_model.predict(X_val)

    baseline_acc = accuracy_score(y_val, y_val_pred_base)
    baseline_f1  = f1_score(y_val, y_val_pred_base, average="macro")

    print("\n✅ Baseline (ALL features)")
    print(f"Accuracy : {baseline_acc:.4f}")
    print(f"Macro F1 : {baseline_f1:.4f}")

    # -----------------
    # ABLATION SETS
    # -----------------
    ablations = {
        "NO_ACADEMIC": config.ACADEMIC_FEATURES,
        "NO_FAMILY": config.FAMILY_FEATURES,
        "NO_LIFESTYLE": config.LIFESTYLE_FEATURES,
    }

    for name, removed_feats in ablations.items():
        print(f"\n🔍 Ablation: {name}")

        keep_idx = get_keep_indices(all_features, removed_feats)

        X_train_ab = X_train[:, keep_idx]
        X_val_ab   = X_val[:, keep_idx]

        model = get_model(model_name)
        model.fit(X_train_ab, y_train)

        y_val_pred = model.predict(X_val_ab)

        acc = accuracy_score(y_val, y_val_pred)
        f1  = f1_score(y_val, y_val_pred, average="macro")

        print(f"Accuracy : {acc:.4f}")
        print(f"Macro F1 : {f1:.4f}")
        print(f"Δ Acc    : {acc - baseline_acc:+.4f}")
        print(f"Δ F1     : {f1 - baseline_f1:+.4f}")

    print("\n🎯 Ablation study complete.")


if __name__ == "__main__":
    run_ablation()
