# Payment Intent Risk Router

A lightweight research prototype for routing natural-language enterprise payment requests into safe execution categories: `allow`, `review`, or `block`.

This is a research prototype, not a production payment system. It uses synthetic data and simplified controls to study a narrow technical problem: whether a status-aware text classifier plus deterministic guardrails can outperform a keyword-only baseline for payment workflow risk routing.

## Project overview

Enterprise payment assistants must translate natural language into workflow actions without ignoring payment status, bank-detail changes, amount thresholds, and auditability constraints. This prototype creates a reproducible experiment around that challenge.

The repository includes:

- A synthetic payment request generator.
- A rule-based keyword baseline.
- An improved status-aware model using TF-IDF, structured features, logistic regression, and conservative guardrails.
- Evaluation metrics and a comparison plot.
- Methodology, limitations, and research positioning documentation.

## Research problem

**Narrow problem:** classify natural-language payment operation requests into risk-routing labels (`allow`, `review`, `block`) using both text semantics and workflow state.

The key question is:

> Can a lightweight status-aware classifier reduce unsafe or incorrect routing compared with a keyword-only baseline, while staying simple enough to run locally and remain interpretable?

## Why the topic matters

Payment workflow automation is sensitive because actions such as scheduling payment runs, generating payment files, releasing holds, cancelling instructions, or changing bank details have different control requirements depending on the current state of an invoice or payment process request. A useful assistant should therefore combine natural-language understanding with deterministic business-control logic.

## Repository structure

```text
payment-intent-risk-router/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Optional parameters:

```bash
python experiments/run_experiment.py --seed 7 --n 2000 --output-dir outputs_seed7
```

Run tests:

```bash
pytest
```

## Methodology summary

1. Generate synthetic payment requests with natural-language text, payment status, amount, vendor age, recent bank-change flag, true intent, and risk label.
2. Split the data into train and test sets using stratification by risk label.
3. Train/evaluate two methods:
   - `keyword_baseline`: deterministic keyword and threshold rules.
   - `status_aware_model`: TF-IDF text features, one-hot status features, numeric features, logistic regression, and conservative guardrail post-processing.
4. Report accuracy, macro F1, weighted F1, classification report, and confusion matrix.
5. Save outputs in the selected output directory.

## Example output

A typical run prints a table similar to:

```text
Experiment complete.
             method  accuracy  macro_f1  weighted_f1
   keyword_baseline    0.6800    0.6400       0.6700
 status_aware_model    0.9000    0.8900       0.9000
Outputs saved to: .../outputs
```

Exact numbers may vary slightly with the random seed and dataset size.

Generated files include:

- `outputs/synthetic_payment_requests.csv`
- `outputs/metrics.csv`
- `outputs/detailed_metrics.json`
- `outputs/metric_comparison.png`

## Limitations

- The dataset is synthetic and intentionally simplified.
- The risk labels are generated from transparent rules rather than real transaction outcomes.
- The model does not perform identity verification, policy retrieval, approval routing, or external system integration.
- The experiment studies routing quality, not full payment execution.
- Production payment assistants would require stricter security, access control, audit logging, data governance, and human review mechanisms.

## Future work

- Add realistic policy documents and evaluate retrieval-grounded control checking.
- Evaluate calibration and abstention under ambiguous requests.
- Add adversarial or prompt-injection-like payment instructions.
- Compare against interpretable tree-based models.
- Extend the synthetic generator to model multi-step payment lifecycles.

## Disclaimer

This repository is a research prototype. It is designed to demonstrate reproducible technical implementation of a focused research idea. It should not be used to approve, modify, cancel, or execute real payments.
