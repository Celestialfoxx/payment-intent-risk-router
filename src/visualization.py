"""Visualization helpers for experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_metric_comparison(metrics_df: pd.DataFrame, output_path: str | Path) -> None:
    """Create a bar chart comparing baseline and improved method metrics."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    methods = metrics_df["method"].tolist()
    macro_f1 = metrics_df["macro_f1"].to_numpy()
    accuracy = metrics_df["accuracy"].to_numpy()

    x = np.arange(len(methods))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, accuracy, width, label="Accuracy")
    ax.bar(x + width / 2, macro_f1, width, label="Macro F1")
    ax.set_ylabel("Score")
    ax.set_title("Payment Request Risk Routing Results")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
