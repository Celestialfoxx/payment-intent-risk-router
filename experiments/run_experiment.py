"""Run the complete reproducible experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as: python experiments/run_experiment.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import KeywordRiskBaseline
from src.data_generator import generate_dataset
from src.evaluation import evaluate_predictions, save_metrics_table
from src.model import StatusAwareRiskModel
from src.preprocessing import split_dataset
from src.visualization import plot_metric_comparison


def run(seed: int = 42, n: int = 1500, output_dir: str | Path = "outputs") -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n=n, seed=seed)
    data_path = output_dir / "synthetic_payment_requests.csv"
    df.to_csv(data_path, index=False)

    train_df, test_df = split_dataset(df, seed=seed)
    methods = {
        "keyword_baseline": KeywordRiskBaseline(),
        "status_aware_model": StatusAwareRiskModel(),
    }

    rows = []
    detailed = {}
    for name, method in methods.items():
        method.fit(train_df)
        preds = method.predict(test_df)
        metrics = evaluate_predictions(test_df["risk_label"], preds)
        rows.append({
            "method": name,
            "accuracy": round(float(metrics["accuracy"]), 4),
            "macro_f1": round(float(metrics["macro_f1"]), 4),
            "weighted_f1": round(float(metrics["weighted_f1"]), 4),
        })
        detailed[name] = {
            "classification_report": metrics["classification_report"],
            "confusion_matrix": metrics["confusion_matrix"].tolist(),
            "labels": metrics["labels"],
        }

    metrics_df = save_metrics_table(rows, output_dir / "metrics.csv")
    with open(output_dir / "detailed_metrics.json", "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)
    plot_metric_comparison(metrics_df, output_dir / "metric_comparison.png")

    print("Experiment complete.")
    print(metrics_df.to_string(index=False))
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    run(seed=args.seed, n=args.n, output_dir=args.output_dir)
