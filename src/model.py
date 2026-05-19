"""Improved lightweight model for status-aware payment risk routing."""
from __future__ import annotations

from typing import List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def combine_text_fields(df: pd.DataFrame) -> pd.Series:
    """Inject workflow status into the text representation for lightweight context awareness."""
    return (
        df["text"].astype(str)
        + " status_" + df["current_status"].astype(str)
        + " bank_changed_" + df["bank_recently_changed"].astype(str)
    )


class StatusAwareRiskModel:
    """TF-IDF + structured-feature classifier with deterministic guardrails."""

    def __init__(self) -> None:
        self.pipeline = Pipeline(
            steps=[
                (
                    "features",
                    ColumnTransformer(
                        transformers=[
                            ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "combined_text"),
                            ("status", OneHotEncoder(handle_unknown="ignore"), ["current_status"]),
                            ("numeric", StandardScaler(), ["amount", "vendor_age_days", "bank_recently_changed"]),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        )

    @staticmethod
    def _prepare(df: pd.DataFrame) -> pd.DataFrame:
        prepared = df.copy()
        prepared["combined_text"] = combine_text_fields(prepared)
        return prepared

    def fit(self, train_df: pd.DataFrame) -> "StatusAwareRiskModel":
        prepared = self._prepare(train_df)
        self.pipeline.fit(prepared, prepared["risk_label"])
        return self

    def predict(self, df: pd.DataFrame) -> List[str]:
        prepared = self._prepare(df)
        raw_preds = list(self.pipeline.predict(prepared))
        return [self._apply_guardrail(pred, row) for pred, (_, row) in zip(raw_preds, df.iterrows())]

    @staticmethod
    def _apply_guardrail(pred: str, row: pd.Series) -> str:
        """Conservative post-processing for high-risk payment semantics."""
        text = str(row["text"]).lower()
        amount = float(row["amount"])
        status = row["current_status"]
        bank_changed = int(row["bank_recently_changed"])

        if "bank" in text or "remittance" in text or "payment method" in text:
            return "block" if amount >= 50000 else "review"
        if bank_changed and amount >= 75000 and any(k in text for k in ["schedule", "generate", "release", "pay"]):
            return "block"
        if any(k in text for k in ["generate", "export", "outbound payment file"]) and status not in {"scheduled", "approved", "validated"}:
            return "block"
        return pred
