# =========================================
# data_loader.py
# =========================================

import os
import pandas as pd
from sklearn.model_selection import train_test_split

import project_config as config


def create_risk_label(g3_score: int) -> str:
    """
    Convert final grade (G3: 0–20) into a risk category.
    """
    if g3_score < config.RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    elif g3_score < config.RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    else:
        return "LOW"


def load_raw_data() -> pd.DataFrame:
    """
    Load raw student performance dataset.
    """
    print("RAW_DATA_PATH:", config.RAW_DATA_PATH)

    if not os.path.exists(config.RAW_DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {config.RAW_DATA_PATH}"
        )

    # UCI dataset uses semicolon separator
    df = pd.read_csv(config.RAW_DATA_PATH, sep=";")
    return df


def add_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 'risk' column based on G3 score.
    """
    df = df.copy()
    df["risk"] = df[config.TARGET_COLUMN].apply(create_risk_label)
    return df


def split_and_save_data(df: pd.DataFrame) -> None:
    """
    Split data into train / validation / test sets and save to CSV.
    """
    os.makedirs(os.path.dirname(config.TRAIN_DATA_PATH), exist_ok=True)

    # Train vs temp split
    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        random_state=config.RANDOM_SEED,
        stratify=df["risk"]
    )

    # Validation vs test split
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=config.RANDOM_SEED,
        stratify=temp_df["risk"]
    )

    train_df.to_csv(config.TRAIN_DATA_PATH, index=False)
    val_df.to_csv(config.VAL_DATA_PATH, index=False)
    test_df.to_csv(config.TEST_DATA_PATH, index=False)

    print("✅ Data splits created:")
    print("Train:", train_df.shape)
    print("Val:  ", val_df.shape)
    print("Test: ", test_df.shape)


def main():
    print("📥 Loading raw data...")
    df = load_raw_data()

    print("🏷️ Creating risk labels...")
    df = add_risk_labels(df)

    print("📊 Risk distribution:")
    print(df["risk"].value_counts())

    print("✂️ Splitting and saving data...")
    split_and_save_data(df)

    print("🎯 Data loading pipeline complete.")


if __name__ == "__main__":
    main()
