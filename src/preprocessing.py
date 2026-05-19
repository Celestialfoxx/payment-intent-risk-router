"""Preprocessing utilities for model training and evaluation."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ["text", "current_status", "amount", "vendor_age_days", "bank_recently_changed"]
TARGET_COLUMN = "risk_label"


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset and perform minimal schema validation."""
    df = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN, "true_intent"])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def split_dataset(df: pd.DataFrame, seed: int = 42, test_size: float = 0.25) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create stratified train/test splits by risk label."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[TARGET_COLUMN],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
