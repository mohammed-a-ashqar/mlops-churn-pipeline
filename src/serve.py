"""Model serving API with Prometheus metrics.

    uvicorn src.serve:app --port 8000

The model is loaded from MODEL_PATH (a joblib file built by `dvc repro`).
Every prediction is counted and timed, and the mean predicted churn
probability is exported so a sudden shift in outputs shows up on a dashboard
before anyone files a ticket.
"""
from __future__ import annotations

import os
import time
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from src.data import FEATURES

PREDICTIONS = Counter("churn_predictions_total", "Predictions served", ["outcome"])
LATENCY = Histogram("churn_predict_latency_seconds", "Prediction latency")
MEAN_PROBA = Gauge("churn_predicted_probability_mean", "Rolling mean of predicted churn probability")

app = FastAPI(title="Churn model", version="1.0")
_window: list[float] = []


class Customer(BaseModel):
    tenure_months: float = Field(ge=0)
    monthly_charges: float = Field(ge=0)
    support_tickets: int = Field(ge=0)
    late_payments: int = Field(ge=0)
    usage_gb: float = Field(ge=0)
    contract_monthly: int = Field(ge=0, le=1)


@lru_cache
def model():
    path = os.getenv("MODEL_PATH", "models/model.joblib")
    if not os.path.exists(path):
        raise RuntimeError(f"model not found at {path}; run `dvc repro` first")
    return joblib.load(path)


@app.get("/health")
def health() -> dict:
    try:
        model()
        return {"status": "ok"}
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.post("/predict")
def predict(customers: list[Customer]) -> dict:
    start = time.perf_counter()
    X = pd.DataFrame([c.model_dump() for c in customers])[FEATURES]
    proba = model().predict_proba(X)[:, 1]
    LATENCY.observe(time.perf_counter() - start)

    for p in proba:
        PREDICTIONS.labels("churn" if p >= 0.5 else "stay").inc()
        _window.append(float(p))
    del _window[:-1000]
    MEAN_PROBA.set(sum(_window) / len(_window))
    return {"churn_probability": [round(float(p), 4) for p in proba]}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
