"""Synthetic customer-churn data.

The generator is deterministic for a given seed, so DVC can cache the output
and every training run can be traced back to the exact data it used.
`drift` shifts the feature distributions to simulate production data that
no longer looks like the training data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FEATURES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "late_payments",
    "usage_gb",
    "contract_monthly",
]
TARGET = "churned"


def generate(n_rows: int, seed: int, drift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.gamma(2.0, 12.0, n_rows) * (1 - 0.5 * drift)
    charges = rng.normal(65 + 25 * drift, 20, n_rows).clip(10, 200)
    tickets = rng.poisson(1.2 + 2.0 * drift, n_rows)
    late = rng.poisson(0.4 + 0.8 * drift, n_rows)
    usage = rng.lognormal(3.0 - 0.6 * drift, 0.6, n_rows)
    monthly = rng.random(n_rows) < (0.45 + 0.3 * drift)

    logit = (
        -1.2
        - 0.06 * tenure
        + 0.025 * (charges - 65)
        + 0.45 * tickets
        + 0.7 * late
        - 0.01 * usage
        + 1.1 * monthly
    )
    p = 1 / (1 + np.exp(-logit))
    churned = rng.random(n_rows) < p

    return pd.DataFrame(
        {
            "tenure_months": tenure.round(1),
            "monthly_charges": charges.round(2),
            "support_tickets": tickets,
            "late_payments": late,
            "usage_gb": usage.round(2),
            "contract_monthly": monthly.astype(int),
            TARGET: churned.astype(int),
        }
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    params = yaml.safe_load(Path(args.params).read_text())["data"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    generate(params["n_rows"], params["seed"]).to_csv(out / "train.csv", index=False)
    # "Production" traffic: same seed family, but drifted.
    generate(2000, params["seed"] + 1, drift=0.0).to_csv(out / "prod_stable.csv", index=False)
    generate(2000, params["seed"] + 2, drift=0.6).to_csv(out / "prod_drifted.csv", index=False)
    print(f"wrote data to {out}/")


if __name__ == "__main__":
    main()
