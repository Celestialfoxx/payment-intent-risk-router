"""Evaluation metrics for payment risk routing experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = ["allow", "review", "block"]


def evaluate_predictions(y_true: Iterable[str], y_pred: Iterable[str]) -> Dict[str, object]:
    """Return standard classification metrics and a confusion matrix."""
    y_true = list(y_true)
    y_pred = list(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "classification_report": classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS),
        "labels": LABELS,
    }


def save_metrics_table(rows: list[dict], output_path: str | Path) -> pd.DataFrame:
    """Save an experiment summary as CSV."""
    df = pd.DataFrame(rows)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
