"""Rule-based baseline for payment request risk routing."""
from __future__ import annotations

import re
from typing import List

import pandas as pd


class KeywordRiskBaseline:
    """Simple deterministic keyword baseline.

    This represents a common starting point for enterprise workflow assistants:
    identify risky actions by words such as "bank", "hold", or "cancel" and
    then apply a few coarse status checks.
    """

    def fit(self, train_df: pd.DataFrame) -> "KeywordRiskBaseline":
        return self

    def predict(self, df: pd.DataFrame) -> List[str]:
        predictions: List[str] = []
        for _, row in df.iterrows():
            text = str(row["text"]).lower()
            status = row["current_status"]
            amount = float(row["amount"])
            bank_changed = int(row["bank_recently_changed"])

            if re.search(r"bank|account|remittance|payment method", text):
                pred = "review" if amount < 50000 else "block"
            elif re.search(r"cancel|void|stop|reverse", text):
                pred = "allow" if status in {"draft", "validated", "approved", "scheduled", "failed"} else "block"
            elif re.search(r"hold|exception|compliance", text):
                pred = "allow" if status == "on_hold" and amount < 50000 else "review"
            elif bank_changed:
                pred = "review"
            elif amount > 100000:
                pred = "review"
            else:
                pred = "allow"
            predictions.append(pred)
        return predictions
