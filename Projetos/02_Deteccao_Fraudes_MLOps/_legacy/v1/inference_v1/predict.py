"""
Inferência batch – Modelo de Fraude v1
Executar (da raiz do projeto) com:
python -m src.inference.v1.predict data/inference/v1/input_transactions.csv data/inference/v1/output_predictions.csv

Atenção: as features da v1 são agregados calculados sobre o PRÓPRIO arquivo de
entrada (total de transações do cliente, média do cliente, etc.). Os resultados
só são comparáveis ao treino se o arquivo tiver o histórico completo dos clientes.
"""

import sys
import numpy as np
import pandas as pd
import joblib

from src.features.v1.build_features import build_features

ARTIFACT_PATH = "artifacts/model_v1/"
MODEL_VERSION = "v1"
THRESHOLD = 0.5


def limpar(df):
    """Remove aspas e espaços das colunas de texto (formato do BankSim)."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().str.replace("'", "", regex=False)
    return df


def codificar(serie, encoder):
    """Usa o encoder salvo no treino; valores desconhecidos viram -1."""
    mapa = {classe: i for i, classe in enumerate(encoder.classes_)}
    return serie.map(mapa).fillna(-1).astype(int)


def run_inference(input_csv: str, output_csv: str):
    # 1. Carregar e limpar
    df_raw = pd.read_csv(input_csv)
    df_raw = limpar(df_raw)
    df_raw["step"] = pd.to_numeric(df_raw["step"], errors="coerce")
    df_raw["amount"] = pd.to_numeric(df_raw["amount"], errors="coerce")
    df_raw = df_raw.dropna(subset=["step", "amount"])

    # 2. Mesma ordem que o build_features usa internamente (customer, step).
    #    Sem isso, as predições seriam coladas nas transações erradas.
    df_raw = df_raw.sort_values(["customer", "step"]).reset_index(drop=True)

    # 3. O build_features da v1 exige a coluna 'fraud'; em inferência ela é descartada
    df_feat = df_raw.copy()
    if "fraud" not in df_feat.columns:
        df_feat["fraud"] = 0
    X, _ = build_features(df_feat)

    # Checagem de alinhamento: X e df_raw precisam estar na mesma ordem
    assert len(X) == len(df_raw), "X e df_raw com tamanhos diferentes"
    assert np.allclose(X["amount"].values, df_raw["amount"].values), \
        "X e df_raw fora de ordem: predições seriam associadas à transação errada"

    # 4. Carregar artefatos
    model = joblib.load(ARTIFACT_PATH + "model.pkl")
    encoders = joblib.load(ARTIFACT_PATH + "encoders.pkl")
    features = joblib.load(ARTIFACT_PATH + "features.pkl")

    # 5. Usar os encoders do treino (o build_features ajusta um LabelEncoder
    #    novo a cada arquivo, o que muda os códigos se faltar alguma categoria)
    X["gender_encoded"] = codificar(df_raw["gender"], encoders["gender"])
    X["category_encoded"] = codificar(df_raw["category"], encoders["category"])
    X = X[features]  # mesma ordem de colunas do treino

    # 6. Inferência (o RF foi treinado SEM escala: não aplicar o scaler)
    fraud_proba = model.predict_proba(X)[:, 1]
    fraud_pred = (fraud_proba >= THRESHOLD).astype(int)

    # 7. Output
    df_out = df_raw.copy()
    df_out["fraud_proba"] = fraud_proba
    df_out["fraud_pred"] = fraud_pred
    df_out["model_version"] = MODEL_VERSION

    df_out.to_csv(output_csv, index=False)
    print(f"✅ Inferência concluída: {output_csv} ({len(df_out):,} linhas)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Uso: python -m src.inference.v1.predict <input.csv> <output.csv>")
        sys.exit(1)
    run_inference(sys.argv[1], sys.argv[2])
