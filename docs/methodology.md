# Methodology

## Research objective

This prototype studies a narrow enterprise AI workflow problem: routing natural-language payment operation requests into `allow`, `review`, or `block` categories using both language features and payment workflow state.

The experiment compares a simple baseline against a lightweight improved method. The purpose is not to simulate an entire enterprise resource planning system, but to isolate one technically meaningful part of AI-assisted payment operations: risk-aware request interpretation.

## Synthetic dataset design

The generator creates rows with the following fields:

- `text`: natural-language payment request.
- `true_intent`: latent request type, such as checking status, scheduling payment, cancelling payment, releasing a hold, updating bank details, or generating a payment file.
- `current_status`: simplified workflow state, such as `draft`, `validated`, `approved`, `scheduled`, `processing`, `paid`, `on_hold`, or `failed`.
- `amount`: synthetic payment amount.
- `vendor_age_days`: synthetic supplier relationship age.
- `bank_recently_changed`: binary indicator for recent bank-detail change.
- `risk_label`: generated control label: `allow`, `review`, or `block`.

The labels are generated from transparent control rules. For example, read-only status checks are generally allowed, bank-detail changes require review or blocking, and payment-file generation is only safe for certain workflow states.

## Baseline method

The baseline is a keyword-and-threshold rule system. It looks for terms such as `bank`, `cancel`, `hold`, or `generate` and combines them with amount and status checks. This baseline is intentionally simple because many early workflow assistants begin with deterministic intent patterns.

## Improved method

The improved method uses:

- TF-IDF text features with unigram and bigram terms.
- One-hot encoded payment status.
- Scaled numeric features for amount, vendor age, and recent bank-change indicator.
- Logistic regression with balanced class weights.
- Conservative deterministic guardrails for sensitive cases such as bank-detail updates and inappropriate payment-file generation.

This keeps the prototype lightweight and interpretable while demonstrating a research idea: combine statistical language classification with explicit workflow constraints.

## Evaluation

The experiment reports:

- Accuracy.
- Macro F1, which gives equal importance to all risk classes.
- Weighted F1, which accounts for class support.
- Classification report.
- Confusion matrix.

Macro F1 is emphasized because a model that performs poorly on the `block` or `review` class could be unsafe even if overall accuracy appears acceptable.

## Reproducibility

The experiment is controlled by a random seed. Running the following command reproduces the default experiment:

```bash
python experiments/run_experiment.py --seed 42 --n 1500 --output-dir outputs
```
