"""Data-drift check: Population Stability Index + Kolmogorov-Smirnov per feature.

Usage:
    python -m src.drift --reference data/train.csv --current data/prod_drifted.csv

Exit code 2 means drift was detected, so a scheduler or CI job can react
(open an incident, trigger retraining) without parsing the output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

from src.data import FEATURES


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI with quantile bins taken from the reference distribution."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant / binary feature: compare category shares
        values = np.union1d(reference, current)
        ref = np.array([(reference == v).mean() for v in values])
        cur = np.array([(current == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        ref = np.histogram(reference, edges)[0] / len(reference)
        cur = np.histogram(current, edges)[0] / len(current)
    ref = np.clip(ref, 1e-6, None)
    cur = np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check(reference: pd.DataFrame, current: pd.DataFrame, psi_alert: float, ks_p: float) -> dict:
    features = {}
    for f in FEATURES:
        p = psi(reference[f].to_numpy(), current[f].to_numpy())
        ks = ks_2samp(reference[f], current[f])
        features[f] = {
            "psi": round(p, 4),
            "ks_stat": round(float(ks.statistic), 4),
            "ks_pvalue": float(f"{ks.pvalue:.3g}"),
            "drift": bool(p > psi_alert or (ks.pvalue < ks_p and p > psi_alert / 2)),
        }
    drifted = [f for f, r in features.items() if r["drift"]]
    return {
        "drift_detected": bool(drifted),
        "drifted_features": drifted,
        "share_drifted": round(len(drifted) / len(FEATURES), 2),
        "features": features,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--reference", default="data/train.csv")
    ap.add_argument("--current", default="data/prod_drifted.csv")
    ap.add_argument("--out", default="reports/drift.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.params).read_text())["drift"]
    report = check(pd.read_csv(args.reference), pd.read_csv(args.current), cfg["psi_alert"], cfg["ks_pvalue"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(f"{'feature':18} {'PSI':>7} {'KS':>7}  drift")
    for f, r in report["features"].items():
        print(f"{f:18} {r['psi']:7.3f} {r['ks_stat']:7.3f}  {'YES' if r['drift'] else '-'}")
    if report["drift_detected"]:
        print(f"\nDRIFT on {report['drifted_features']} -> retraining recommended")
        raise SystemExit(2)
    print("\nno drift")


if __name__ == "__main__":
    main()
