"""Train, evaluate, track in MLflow, and promote only if the quality gate passes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, TARGET

MODEL_NAME = "churn-classifier"


def build_model(cfg: dict) -> Pipeline:
    if cfg["model"] == "logistic_regression":
        clf = LogisticRegression(C=cfg["C"], max_iter=1000)
    else:
        clf = GradientBoostingClassifier(
            n_estimators=cfg["n_estimators"],
            learning_rate=cfg["learning_rate"],
            max_depth=cfg["max_depth"],
            random_state=0,
        )
    pre = ColumnTransformer([("num", StandardScaler(), FEATURES)])
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--data", default="data/train.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = ap.parse_args()

    params = yaml.safe_load(Path(args.params).read_text())
    df = pd.read_csv(args.data)
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=params["data"]["test_size"], random_state=0, stratify=y
    )

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("churn")
    with mlflow.start_run() as run:
        mlflow.log_params(params["train"])
        mlflow.log_param("n_rows", len(df))
        model = build_model(params["train"]).fit(X_tr, y_tr)
        metrics = evaluate(model, X_te, y_te)
        mlflow.log_metrics(metrics)

        passed = metrics["roc_auc"] >= params["gate"]["min_roc_auc"]
        mlflow.set_tag("quality_gate", "passed" if passed else "failed")
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_te, model.predict_proba(X_te)[:, 1]),
            registered_model_name=MODEL_NAME if passed else None,
            # we trained this model ourselves in this run, so its tree type is trusted
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        if passed:
            client = MlflowClient()
            versions = client.search_model_versions(f"name='{MODEL_NAME}'")
            latest = max(versions, key=lambda v: int(v.version))
            client.set_registered_model_alias(MODEL_NAME, "champion", latest.version)
            metrics["registered_version"] = int(latest.version)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    metrics.update({"quality_gate": "passed" if passed else "failed", "run_id": run.info.run_id})
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    if not passed:
        raise SystemExit("quality gate failed: model not promoted")


if __name__ == "__main__":
    main()
