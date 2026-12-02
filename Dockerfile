FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir numpy pandas scipy scikit-learn joblib pyyaml fastapi uvicorn prometheus-client
COPY src ./src
COPY models ./models
ENV MODEL_PATH=/app/models/model.joblib
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
