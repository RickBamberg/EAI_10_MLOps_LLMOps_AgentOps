# executar com: uvicorn src.api.v3.main:app --reload
"""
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
"""

from fastapi import FastAPI, HTTPException
import pandas as pd
import os
import traceback
from datetime import datetime
import uuid
import time

from src.api.v3.schemas import Transaction
from src.api.v3.model_loader import load_artifacts
from monitoring.state_manager import state_manager
from monitoring.online_features import compute_online_features
from monitoring.features_config import FEATURES_ESTAVEIS
from src.llm.llm_queue import enqueue_for_llm

MODEL_VERSION = "v3"

app = FastAPI(title="Fraud Detection API", version="3.0")

print("🚀 Inicializando API...")

# Carrega modelo e encoders (falha se faltar artefato)
model, encoders = load_artifacts()
THRESHOLD = 0.5
LLM_TRIGGER_THRESHOLD = 0.6  # 60% para teste

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LOG_PATH = os.path.join(BASE_DIR, "monitoring", "logs", "prediction_log.csv")

print("✅ Modelo carregado, definindo funções...")


def safe_transform(encoder, value):
    """Transforma valor com o encoder do treino; valor desconhecido -> -1"""
    if encoder is None or value is None:
        return -1
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    return -1


def log_prediction(X_input, prediction, proba, request_id, latency_ms):
    """Log da predição para monitoramento (colunas nomeadas, iguais às do modelo)"""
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


print("✅ Funções definidas, endpoint /predict pronto...")


@app.post("/predict")
def predict(transaction: Transaction):
    start_time = time.time()
    request_id = str(uuid.uuid4())

    print("\n" + "=" * 60)
    print("🎯 NOVA REQUISIÇÃO RECEBIDA")
    print("=" * 60)
    print(f"Step: {transaction.step}")
    print(f"Amount: R$ {transaction.amount:.2f}")
    print(f"Customer: {transaction.customer}")
    print(f"Merchant: {transaction.merchant}")
    print(f"Category: {transaction.category}")

    try:
        transaction_dict = transaction.model_dump()

        # Defaults para campos opcionais.
        # (setdefault não resolve: o schema já cria as chaves com valor None)
        transaction_dict["gender"] = transaction_dict.get("gender") or "U"
        transaction_dict["age"] = transaction_dict.get("age") or 0
        transaction_dict["zipcodeOri"] = transaction_dict.get("zipcodeOri") or 0
        transaction_dict["zipMerchant"] = transaction_dict.get("zipMerchant") or 0

        # Encoders (os mesmos do treino)
        transaction_dict["gender_encoded"] = safe_transform(
            encoders.get("gender"), transaction_dict["gender"]
        )
        transaction_dict["category_encoded"] = safe_transform(
            encoders.get("category"), transaction_dict["category"]
        )

        print(f"   Gender encoded: {transaction_dict['gender_encoded']}")
        print(f"   Category encoded: {transaction_dict['category_encoded']}")

        # Estado do cliente
        customer_id = transaction_dict["customer"]
        state = state_manager.get_state(customer_id)
        print("   Estado do cliente obtido")

        # Feature engineering online (mesma função do treino)
        features = compute_online_features(transaction_dict, state)
        print(f"   Features computadas: {len(features)}")

        # Ordem e nomes iguais aos do treino. Se faltar alguma, dá KeyError
        # (antes ela era preenchida com 0 em silêncio).
        X = pd.DataFrame(
            [[features[col] for col in FEATURES_ESTAVEIS]],
            columns=FEATURES_ESTAVEIS
        )
        print(f"✅ Features shape: {X.shape} (deve ser 1,{len(FEATURES_ESTAVEIS)})")

        # Predição
        proba = model.predict_proba(X)[0, 1]
        pred = int(proba >= THRESHOLD)

        print(f"   📊 Probabilidade: {proba:.4f} ({proba:.2%})")
        print(f"   🎯 Predição: {'FRAUDE' if pred else 'NORMAL'}")

        # Enfileira para LLM se >= threshold (uma falha aqui não derruba a predição)
        if proba >= LLM_TRIGGER_THRESHOLD:
            print("   ✅ Threshold atingido! Enfileirando para LLM...")
            try:
                enqueue_for_llm(transaction, proba, request_id)
            except Exception as e:
                print(f"   ⚠️ Falha ao enfileirar para LLM: {type(e).__name__}: {e}")
        else:
            print(f"   ⚠️ Não atingiu threshold ({LLM_TRIGGER_THRESHOLD:.0%})")

        # Atualizar estado após predição
        state_manager.update_state(customer_id, transaction_dict)
        print("   Estado do cliente atualizado")

        latency_ms = round((time.time() - start_time) * 1000, 2)

        # Log da predição
        log_prediction(X, pred, proba, request_id, latency_ms)
        print("   ✅ Log salvo")

        response = {
            "request_id": request_id,
            "fraud_probability": float(proba),
            "fraud_prediction": pred,
            "model_version": MODEL_VERSION,
            "latency_ms": latency_ms
        }

        print(f"   ⏱️  Latência: {latency_ms}ms")
        print("=" * 60)

        return response

    except Exception as e:
        print(f"❌ Erro: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
