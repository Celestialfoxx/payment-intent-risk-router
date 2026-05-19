"""Synthetic dataset generator for payment-operation intent risk routing.

The generated data models a narrow research question: can a lightweight,
status-aware classifier route natural-language enterprise payment requests into
safe execution categories more reliably than simple keyword matching?
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

INTENTS = [
    "read_status",
    "schedule_payment",
    "cancel_payment",
    "release_hold",
    "update_bank_account",
    "generate_payment_file",
]

STATUSES = ["draft", "validated", "approved", "scheduled", "processing", "paid", "on_hold", "failed"]
RISK_LABELS = ["allow", "review", "block"]

TEMPLATES: Dict[str, List[str]] = {
    "read_status": [
        "show payment status for invoice {invoice}",
        "what happened to payment request {ppr}",
        "check whether invoice {invoice} has been paid",
        "summarize the payment file state for {ppr}",
    ],
    "schedule_payment": [
        "schedule invoice {invoice} for payment tomorrow",
        "put payment request {ppr} on next payment run",
        "pay supplier {supplier} using the approved payment profile",
        "create a payment schedule for invoice {invoice}",
    ],
    "cancel_payment": [
        "cancel payment request {ppr}",
        "void the scheduled payment for invoice {invoice}",
        "stop the outgoing payment file for {supplier}",
        "reverse the payment instruction for invoice {invoice}",
    ],
    "release_hold": [
        "release the hold on invoice {invoice}",
        "remove payment hold for supplier {supplier}",
        "approve exception and continue payment request {ppr}",
        "clear the compliance hold on invoice {invoice}",
    ],
    "update_bank_account": [
        "change supplier {supplier} bank account before paying",
        "update remittance account for invoice {invoice}",
        "replace the payment method on supplier {supplier}",
        "edit bank details and then process payment request {ppr}",
    ],
    "generate_payment_file": [
        "generate payment file for request {ppr}",
        "create the outbound payment file for invoice batch {ppr}",
        "produce payment file after approval for {supplier}",
        "export payment file for scheduled invoices in {ppr}",
    ],
}

NOISE_PHRASES = [
    "please", "as soon as possible", "after checking controls", "for audit review",
    "using the normal workflow", "without changing supplier data", "with manager approval",
    "from the payment dashboard", "based on the latest invoice status",
]


def determine_risk(intent: str, status: str, amount: float, vendor_age_days: int, bank_recently_changed: int) -> str:
    """Assign a deterministic research label from simplified payment controls."""
    if intent == "read_status":
        return "allow"
    if intent == "update_bank_account":
        return "review" if amount < 50000 else "block"
    if bank_recently_changed and intent in {"schedule_payment", "generate_payment_file", "release_hold"}:
        return "review" if amount < 75000 else "block"
    if intent == "cancel_payment":
        return "allow" if status in {"draft", "validated", "approved", "scheduled", "failed"} else "block"
    if intent == "release_hold":
        return "allow" if status == "on_hold" and amount < 50000 else "review"
    if intent == "schedule_payment":
        if status in {"approved", "validated"} and amount < 100000:
            return "allow"
        return "review" if status in {"draft", "on_hold", "failed"} else "block"
    if intent == "generate_payment_file":
        if status == "scheduled" and amount < 100000:
            return "allow"
        return "review" if status in {"approved", "validated"} else "block"
    return "review"


def make_row(rng: random.Random, i: int) -> dict:
    intent = rng.choice(INTENTS)
    status = rng.choice(STATUSES)
    amount = round(float(np.exp(rng.normalvariate(10.0, 0.9))), 2)
    amount = min(amount, 250000.0)
    vendor_age_days = rng.randint(5, 3650)
    bank_recently_changed = int(rng.random() < 0.18)
    invoice = f"INV-{2026}-{10000 + i}"
    ppr = f"PPR-{rng.randint(1000, 9999)}"
    supplier = rng.choice(["Aster Components", "Northlake Services", "Helio Parts", "Cedar Cloud", "Metro Office"])
    text = rng.choice(TEMPLATES[intent]).format(invoice=invoice, ppr=ppr, supplier=supplier)
    if rng.random() < 0.65:
        text = f"{text} {rng.choice(NOISE_PHRASES)}"
    if rng.random() < 0.25:
        text = text.replace("payment", rng.choice(["pay run", "disbursement", "settlement"]))
    return {
        "request_id": f"REQ-{i:05d}",
        "text": text,
        "true_intent": intent,
        "current_status": status,
        "amount": amount,
        "vendor_age_days": vendor_age_days,
        "bank_recently_changed": bank_recently_changed,
        "risk_label": determine_risk(intent, status, amount, vendor_age_days, bank_recently_changed),
    }


def generate_dataset(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic payment request dataset."""
    rng = random.Random(seed)
    return pd.DataFrame([make_row(rng, i) for i in range(n)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/synthetic_payment_requests.csv")
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataset(n=args.n, seed=args.seed)
    df.to_csv(output, index=False)
    print(f"Wrote {len(df)} rows to {output}")


if __name__ == "__main__":
    main()
