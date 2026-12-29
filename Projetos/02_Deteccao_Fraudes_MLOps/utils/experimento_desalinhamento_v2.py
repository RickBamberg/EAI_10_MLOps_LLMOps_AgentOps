"""
Experimento: desalinhamento treino x API na v2

Pergunta: quanto o modelo v2 perde quando é servido com as features simplificadas da
API stateless (src/features/v2/build_features_api.py), em vez das features com histórico
do cliente usadas no treino?

Como funciona:
  1. Refaz o mesmo split do treino (test_size=0.2, stratify, random_state=42)
  2. Para as MESMAS transações de teste calcula dois conjuntos de features:
       - treino: simulação do histórico do cliente (src/features/v2/build_features.py)
       - API   : aproximações sem histórico (build_features_api_df)
  3. Aplica o mesmo model_v2.pkl nos dois e compara as métricas

Uso (da raiz do projeto, depois de rodar o treino da v2):
    python -m utils.experimento_desalinhamento_v2
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score
)

from src.data.load_data import carregar_dados
from src.features.v2.build_features import preparar, build_features
from src.features.v2.build_features_api import build_features_api_df

DATA_PATH = "data/raw/v2/bs140513_032310_v2.csv"
MODEL_PATH = "artifacts/model_v2/model_v2.pkl"
ENCODERS_PATH = "artifacts/model_v2/encoders_v2.pkl"
OUT_PATH = "doc/v2/desalinhamento_treino_vs_api.json"
LIMIAR = 0.5

FEATURES_DE_HISTORICO = [
    "qtd_transacoes", "alert_freq", "alert_valor", "valor_relativo_cliente",
    "amount_media_5steps", "primeira_tx_merchant", "num_zipcodes_cliente",
]


def metricas(y_true, proba):
    pred = (proba >= LIMIAR).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "fraud_rate_pred": float(pred.mean()),
        "fraudes_detectadas": int(((pred == 1) & (np.asarray(y_true) == 1)).sum()),
    }


def main():
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)

    df = carregar_dados(DATA_PATH)
    df, enc_treino = preparar(df)

    # Os encoders do treino e os salvos precisam ser equivalentes
    for nome in ("gender", "category"):
        assert list(enc_treino[nome].classes_) == list(encoders[nome].classes_), \
            f"Classes de {nome} diferem entre preparar() e encoders_v2.pkl"

    print("⏳ Simulando o histórico dos clientes (alguns minutos)...")
    X, y = build_features(df)

    # Mesmo split do treino
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Transações brutas correspondentes ao X_test (build_features ordena por step)
    df_ordenado = df.sort_values("step", kind="stable").reset_index(drop=True)
    tx_test = df_ordenado.loc[X_test.index]
    assert np.allclose(X_test["amount"].values, tx_test["amount"].values), \
        "X_test e as transações brutas estão fora de ordem"

    # Features como a API stateless as calcula
    X_api = build_features_api_df(tx_test, encoders)

    colunas = list(model.feature_names_in_)
    X_test = X_test[colunas]
    X_api = X_api[colunas]

    proba_treino = model.predict_proba(X_test)[:, 1]
    proba_api = model.predict_proba(X_api)[:, 1]

    res_treino = metricas(y_test, proba_treino)
    res_api = metricas(y_test, proba_api)

    print(f"\nTeste: {len(y_test):,} transações | fraudes: {int(y_test.sum())} | limiar {LIMIAR}\n")
    print(f"{'métrica':20s} {'features do treino':>20s} {'features da API v2':>20s} {'perda':>10s}")
    for k in ["roc_auc", "pr_auc", "precision", "recall", "f1"]:
        print(f"{k:20s} {res_treino[k]:20.4f} {res_api[k]:20.4f} {res_api[k] - res_treino[k]:+10.4f}")
    print(f"{'fraudes detectadas':20s} {res_treino['fraudes_detectadas']:20d} {res_api['fraudes_detectadas']:20d}")
    print(f"{'taxa de alertas':20s} {res_treino['fraud_rate_pred']:20.4f} {res_api['fraud_rate_pred']:20.4f}")

    print("\nFeatures que dependem do histórico (média no treino x na API; mediana para valor_relativo):")
    comparacao = {}
    for c in FEATURES_DE_HISTORICO:
        if c == "valor_relativo_cliente":
            a, b = float(X_test[c].median()), float(X_api[c].median())
        else:
            a, b = float(X_test[c].mean()), float(X_api[c].mean())
        comparacao[c] = {"treino": a, "api": b}
        print(f"  {c:25s} treino={a:12.4f} | api={b:12.4f}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "n_teste": int(len(y_test)),
            "limiar": LIMIAR,
            "features_treino": res_treino,
            "features_api_v2": res_api,
            "features_de_historico": comparacao,
        }, f, indent=2)
    print(f"\n📄 Resultado salvo em {OUT_PATH}")


if __name__ == "__main__":
    main()
