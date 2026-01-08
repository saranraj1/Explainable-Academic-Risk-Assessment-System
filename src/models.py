# =========================================
# models.py
# =========================================

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def get_logistic_regression():
    """
    Baseline linear model.
    Interpretable and strong for tabular data.
    """
    return LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=-1
    )


def get_random_forest():
    """
    Non-linear ensemble model.
    Captures feature interactions.
    """
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )


def get_xgboost():
    """
    Gradient boosting model.
    Strong performance on tabular data.
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError(
            "XGBoost is not installed. Run: pip install xgboost"
        )

    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1
    )


def get_model(model_name: str):
    """
    Factory method to return a model by name.
    """
    model_name = model_name.lower()

    if model_name == "logistic_regression":
        return get_logistic_regression()

    elif model_name == "random_forest":
        return get_random_forest()

    elif model_name == "xgboost":
        return get_xgboost()

    else:
        raise ValueError(f"Unknown model name: {model_name}")
