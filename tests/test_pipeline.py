import numpy as np
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from src.data import FEATURES, TARGET, generate
from src.drift import check, psi
from src.train import build_model, evaluate

CFG = {"model": "gradient_boosting", "n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "C": 1.0}


def test_data_is_deterministic():
    assert generate(100, 7).equals(generate(100, 7))


def test_model_beats_quality_gate():
    df = generate(4000, 1)
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df[TARGET], test_size=0.25, random_state=0)
    metrics = evaluate(build_model(CFG).fit(X_tr, y_tr), X_te, y_te)
    assert metrics["roc_auc"] > 0.75


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6


def test_drift_detected_only_when_data_shifts():
    ref = generate(4000, 1)
    assert not check(ref, generate(2000, 2), 0.2, 0.01)["drift_detected"]
    assert check(ref, generate(2000, 3, drift=0.6), 0.2, 0.01)["drift_detected"]


def test_api_predicts(tmp_path, monkeypatch):
    import joblib
    df = generate(2000, 1)
    path = tmp_path / "model.joblib"
    joblib.dump(build_model(CFG).fit(df[FEATURES], df[TARGET]), path)
    monkeypatch.setenv("MODEL_PATH", str(path))

    from src import serve
    serve.model.cache_clear()
    client = TestClient(serve.app)
    row = df[FEATURES].iloc[0].to_dict()
    r = client.post("/predict", json=[row, row])
    assert r.status_code == 200
    assert len(r.json()["churn_probability"]) == 2
    assert "churn_predictions_total" in client.get("/metrics").text
