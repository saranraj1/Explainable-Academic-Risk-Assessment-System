# =========================================
# project_config.py
# =========================================

import os

# -----------------
# GENERAL
# -----------------
PROJECT_NAME = "Explainable Academic Risk Assessment"
RANDOM_SEED = 42

# -----------------
# PROJECT ROOT
# -----------------
PROJECT_ROOT = r"C:\Explain AI"

# -----------------
# DATA DIRECTORIES
# -----------------
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

RAW_DATA_PATH = os.path.join(
    DATA_DIR,
    "raw",
    "student-mat.csv"
)

# -----------------
# SPLITS (ABSOLUTE PATHS)
# -----------------
TRAIN_DATA_PATH = os.path.join(
    DATA_DIR,
    "splits",
    "train.csv"
)

VAL_DATA_PATH = os.path.join(
    DATA_DIR,
    "splits",
    "val.csv"
)

TEST_DATA_PATH = os.path.join(
    DATA_DIR,
    "splits",
    "test.csv"
)

# -----------------
# PROCESSED DATA OUTPUT
# -----------------
PROCESSED_DATA_PATH = os.path.join(
    DATA_DIR,
    "processed",
    "preprocessed_data.joblib"
)

# -----------------
# OUTPUT DIRECTORIES
# -----------------
MODEL_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "models")
EXPLANATION_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "explanations")
FIGURE_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")

# -----------------
# TARGET & RISK LOGIC
# -----------------
TARGET_COLUMN = "G3"  # Final grade (0–20)

RISK_THRESHOLDS = {
    "HIGH": 10,      # G3 < 10
    "MEDIUM": 14    # 10 <= G3 < 14
}

RISK_LABELS = ["LOW", "MEDIUM", "HIGH"]

# -----------------
# FEATURE GROUPS
# -----------------
ACADEMIC_FEATURES = [
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "absences"
]

FAMILY_FEATURES = [
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "famsize",
    "Pstatus"
]

LIFESTYLE_FEATURES = [
    "health",
    "freetime",
    "traveltime"
]

# -----------------
# DATA SPLITS
# -----------------
TEST_SIZE = 0.2
VAL_SIZE = 0.1

# -----------------
# MODELS
# -----------------
MODELS_TO_TRAIN = [
    "logistic_regression",
    "random_forest",
    "xgboost"
]

# -----------------
# EXPLAINABILITY
# -----------------
EXPLANATION_SAMPLE_SIZE = 100
