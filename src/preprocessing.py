# =========================================
# preprocessing.py
# =========================================

import os
import pandas as pd
import joblib

from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer

from src import project_config as config


def load_splits():
    train_df = pd.read_csv(config.TRAIN_DATA_PATH)
    val_df   = pd.read_csv(config.VAL_DATA_PATH)
    test_df  = pd.read_csv(config.TEST_DATA_PATH)
    return train_df, val_df, test_df


def get_feature_lists(X):
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_features   = X.select_dtypes(exclude=["object"]).columns.tolist()
    return categorical_features, numerical_features


def build_preprocessor(categorical_features, numerical_features):
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    numerical_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, categorical_features),
            ("num", numerical_transformer, numerical_features),
        ]
    )

    return preprocessor


def preprocess_and_save():
    print("📂 Loading data splits...")
    train_df, val_df, test_df = load_splits()

    # -----------------
    # LABEL ENCODING
    # -----------------
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["risk"])
    y_val   = label_encoder.transform(val_df["risk"])
    y_test  = label_encoder.transform(test_df["risk"])

    X_train = train_df.drop(columns=["risk"])
    X_val   = val_df.drop(columns=["risk"])
    X_test  = test_df.drop(columns=["risk"])

    print("🔍 Identifying feature types...")
    categorical_features, numerical_features = get_feature_lists(X_train)

    print("⚙️ Building preprocessing pipeline...")
    preprocessor = build_preprocessor(
        categorical_features,
        numerical_features
    )

    print("🧪 Fitting preprocessor on TRAIN data...")
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed   = preprocessor.transform(X_val)
    X_test_processed  = preprocessor.transform(X_test)

    os.makedirs(os.path.dirname(config.PROCESSED_DATA_PATH), exist_ok=True)

    print("💾 Saving processed datasets...")
    joblib.dump(
        {
            "X_train": X_train_processed,
            "y_train": y_train,
            "X_val": X_val_processed,
            "y_val": y_val,
            "X_test": X_test_processed,
            "y_test": y_test,
            "preprocessor": preprocessor,
            "label_encoder": label_encoder,
            "class_mapping": dict(
                zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))
            )
        },
        config.PROCESSED_DATA_PATH
    )

    print("✅ Preprocessing complete.")
    print("📦 Saved to:", config.PROCESSED_DATA_PATH)
    print("🏷️ Label mapping:", dict(
        zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))
    ))


if __name__ == "__main__":
    preprocess_and_save()
