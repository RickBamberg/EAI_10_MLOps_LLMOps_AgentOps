"""
Teste de consistência treino x API (v3)

O que faz:
  1. Pega as primeiras N transações de um cliente do dataset, em ordem de step
  2. Calcula as features esperadas com a lógica do treino
     (StateManager + compute_online_features + encoders_v3.pkl)
  3. Envia as mesmas transações para a API (POST /predict)
  4. Lê o prediction_log.csv pelos request_id e compara as 12 features e a probabilidade

Uso (com a API rodando, a partir da raiz do projeto):
  python -m utils.test_replay_v3 [customer] [n_transacoes]

Atenção: a API guarda o estado do cliente em memória. Para repetir o teste com o
mesmo cliente, reinicie a API antes (sem argumento, o script sorteia um cliente).
"""

import sys
import joblib
import numpy as np
import pandas as pd
import requests

from src.data.load_data import carregar_dados
from monitoring.state_manager import StateManager
from monitoring.online_features import compute_online_features
from monitoring.features_config import FEATURES_ESTAVEIS

API_URL = "http://127.0.0.1:8000/predict"
DATA_PATH = "data/raw/v2/bs140513_032310_v2.csv"
MODEL_PATH = "artifacts/model_v3/model_v3.pkl"
ENCODERS_PATH = "artifacts/model_v3/encoders_v3.pkl"
LOG_PATH = "monitoring/logs/prediction_log.csv"


def main():
    df = carregar_dados(DATA_PATH)

    customer = sys.argv[1] if len(sys.argv) > 1 else df["customer"].sample(1).iloc[0]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    sub = (
        df[df["customer"] == customer]
        .sort_values("step", kind="stable")
        .head(n)
        .copy()
    )
    if sub.empty:
        print(f"❌ Cliente {customer} não encontrado no dataset.")
        sys.exit(1)

    print(f"Cliente: {customer} | transações: {len(sub)}")

    # ---- Preparação igual à do train_v3.py ----
    encoders = joblib.load(ENCODERS_PATH)
    sub["gender"] = sub["gender"].fillna("U")
    sub["age"] = pd.to_numeric(sub["age"], errors="coerce").fillna(0).astype(int)
    sub["gender_encoded"] = encoders["gender"].transform(sub["gender"].astype(str))
    sub["category_encoded"] = encoders["category"].transform(sub["category"].astype(str))

    # ---- Features esperadas (simulação do treino) ----
    sm = StateManager()
    esperado = []
    for _, row in sub.iterrows():
        tx = row.to_dict()
        state = sm.get_state(tx["customer"])
        esperado.append(compute_online_features(tx, state))
        sm.update_state(tx["customer"], tx)
    exp = pd.DataFrame(esperado)[FEATURES_ESTAVEIS].astype(float)

    model = joblib.load(MODEL_PATH)
    proba_esperada = model.predict_proba(exp)[:, 1]

    # ---- Envio para a API, na mesma ordem ----
    request_ids, proba_api = [], []
    for _, r in sub.iterrows():
        payload = {
            "step": int(r["step"]),
            "amount": float(r["amount"]),
            "customer": str(r["customer"]),
            "merchant": str(r["merchant"]),
            "category": str(r["category"]),
            "zipcodeOri": str(r["zipcodeOri"]),
            "zipMerchant": str(r["zipMerchant"]),
            "gender": str(r["gender"]),
            "age": int(r["age"]),
        }
        resp = requests.post(API_URL, json=payload, timeout=30)
        if resp.status_code != 200:
            print(f"❌ API retornou {resp.status_code}: {resp.text}")
            sys.exit(1)
        body = resp.json()
        request_ids.append(body["request_id"])
        proba_api.append(body["fraud_probability"])

    # ---- Features que a API gravou no log ----
    log = pd.read_csv(LOG_PATH, low_memory=False).set_index("request_id")
    got = log.loc[request_ids, FEATURES_ESTAVEIS].astype(float).reset_index(drop=True)

    # ---- Comparação ----
    iguais = np.isclose(got.values, exp.values, rtol=1e-9, atol=1e-9)
    prob_ok = np.isclose(np.array(proba_api), proba_esperada, rtol=0, atol=1e-9)

    print("\nFeatures (API x treino):")
    colunas_ruins = [c for j, c in enumerate(FEATURES_ESTAVEIS) if not iguais[:, j].all()]
    if not colunas_ruins:
        print(f"  ✅ {len(sub)} transações x {len(FEATURES_ESTAVEIS)} features idênticas")
    else:
        for c in colunas_ruins:
            j = FEATURES_ESTAVEIS.index(c)
            linhas = np.where(~iguais[:, j])[0]
            print(f"  ❌ {c}: diverge em {len(linhas)} linha(s), ex. linha {linhas[0]}: "
                  f"API={got.iloc[linhas[0]][c]} | treino={exp.iloc[linhas[0]][c]}")

    print("Probabilidades (API x modelo no X do treino):")
    if prob_ok.all():
        print(f"  ✅ idênticas ({len(sub)} transações)")
    else:
        pior = np.abs(np.array(proba_api) - proba_esperada).max()
        print(f"  ❌ divergem em {(~prob_ok).sum()} transação(ões); maior diferença: {pior:.6f}")


if __name__ == "__main__":
    main()
