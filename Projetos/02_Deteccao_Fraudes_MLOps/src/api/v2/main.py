# executar com: uvicorn src.api.v2.main:app
#               uvicorn src.api.v2.main:app --port 8001
"""
API v2 – stateless (uma transação por vez, sem histórico do cliente).

Exemplo de requisição para teste:
{
  "step": 10,
  "amount": 950.0,
  "customer": "C123",
  "merchant": "M456",
  "category": "es_food",
  "gender": "F",
  "age": 3
}

Limitação conhecida: as features que dependem do histórico são aproximadas
(ver src/features/v2/build_features_api.py). A v3 mantém o estado do cliente.
"""

from fastapi import FastAPI, HTTPException
import os
import uuid
import time
import traceback
from datetime import datetime

from src.api.v2.schemas import Transaction
from src.api.v2.model_loader import load_artifacts
from src.features.v2.build_features_api import build_features_api

MODEL_VERSION = "v2"

app = FastAPI(title="Fraud Detection API", version="2.0")

model, encoders = load_artifacts()
THRESHOLD = 0.5

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LOG_PATH = os.path.join(BASE_DIR, "monitoring", "logs", "prediction_log.csv")


def log_prediction(X_input, prediction, proba, request_id, latency_ms):
    """Log da predição para monitoramento (mesmo formato da v3)"""
    log_df = X_input.copy()
    log_df["prediction"] = int(prediction)
    log_df["probability"] = float(proba)
    log_df["model_version"] = MODEL_VERSION
    log_df["request_id"] = request_id
    log_df["latency_ms"] = latency_ms
    log_df["timestamp"] = datetime.now()

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    file_exists = os.path.isfile(LOG_PATH)
    log_df.to_csv(LOG_PATH, mode="a", header=not file_exists, index=False)


@app.post("/predict")
def predict(transaction: Transaction):
    start_time = time.time()
    request_id = str(uuid.uuid4())

    try:
        X = build_features_api(transaction.model_dump(), encoders)

        proba = model.predict_proba(X)[0, 1]
        pred = int(proba >= THRESHOLD)

        latency_ms = round((time.time() - start_time) * 1000, 2)

        log_prediction(X, pred, proba, request_id, latency_ms)

        print(f"[v2] {request_id[:8]} | prob={proba:.4f} | pred={pred} | {latency_ms}ms")

        return {
            "request_id": request_id,
            "fraud_probability": float(proba),
            "fraud_prediction": pred,
            "model_version": MODEL_VERSION,
            "latency_ms": latency_ms
        }

    except Exception as e:
        print(f"❌ Erro: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
