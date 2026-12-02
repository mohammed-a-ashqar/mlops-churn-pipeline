# mlops-churn-pipeline

End-to-end MLOps for a churn model: **versioned data, tracked experiments, a quality gate before promotion, a monitored serving API, drift detection, and infrastructure as code for SageMaker.**

```
dvc repro
  prepare ─► train ──────────────► quality gate ──► MLflow registry (alias: champion)
  (data v)   (MLflow params,        ROC-AUC ≥ 0.75      │
              metrics, model)                           ▼
                                           Docker ─► FastAPI /predict + /metrics ─► Prometheus / Grafana
                                                      │
                                           Terraform ─► SageMaker endpoint (data capture ─► drift check)
```

## What each part does

| step | tool | file |
|---|---|---|
| data generation and versioning | DVC (`dvc.yaml`, `params.yaml`) | `src/data.py` |
| training, metrics, model logging | MLflow tracking + model registry | `src/train.py` |
| quality gate | a model below `gate.min_roc_auc` is never registered; CI fails | `src/train.py` |
| promotion | `champion` alias moved to the new registry version | `src/train.py` |
| serving | FastAPI, Pydantic validation, Prometheus metrics (count, latency, mean predicted probability) | `src/serve.py` |
| drift detection | PSI + Kolmogorov-Smirnov per feature; exit code 2 on drift so schedulers can react | `src/drift.py` |
| container | Docker image with health check | `Dockerfile` |
| cloud deployment | Terraform: private versioned S3 bucket, least-privilege IAM role, SageMaker model, endpoint config with 20 % data capture, endpoint, CloudWatch 5xx alarm | `infra/terraform/` |
| CI | tests, `dvc repro`, drift check must fire on drifted traffic, artefacts uploaded | `.github/workflows/ci.yml` |

## Results

Training run (`metrics.json`): ROC-AUC **0.797**, accuracy 0.796, quality gate **passed**, registered as `churn-classifier` version 1 with alias `champion`.

Drift check, training data vs. two kinds of production traffic:

| feature | PSI (stable traffic) | PSI (drifted traffic) |
|---|---|---|
| tenure_months | < 0.01 | **0.246** |
| monthly_charges | < 0.01 | **0.472** |
| support_tickets | < 0.01 | **0.670** |
| late_payments | < 0.01 | **0.262** |
| usage_gb | < 0.01 | **0.312** |
| contract_monthly | 0.001 | 0.117 |

Stable traffic passes; drifted traffic raises a retraining alert on all six features.

## Run

```bash
pip install -r requirements.txt
dvc repro                                   # or: python -m src.data && python -m src.train
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m src.drift --current data/prod_drifted.csv
uvicorn src.serve:app --port 8000
pytest -q

cd infra/terraform && terraform init && terraform plan -var="model_version=1" -var="image_uri=<ecr image>"
```
