"""
Features v2 – simulação do histórico do cliente, transação a transação.

Calcula as 12 features estáveis na ordem de `step`, com a mesma lógica usada
pela API (StateManager + compute_online_features). Assim o treino enxerga os
mesmos valores que a API enxerga quando recebe o histórico do cliente.

Uso:
    df, encoders = preparar(df)    # limpeza + LabelEncoders
    X, y = build_features(df)      # simulação online
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from monitoring.state_manager import StateManager
from monitoring.online_features import compute_online_features
from monitoring.features_config import FEATURES_ESTAVEIS


def preparar(df):
    """
    Limpeza mínima + encoders de gender e category.
    Retorna (df_preparado, encoders). Os encoders precisam ser salvos junto com o
    modelo, porque a API usa os mesmos códigos.
    """
    df = df.copy()

    df["gender"] = df["gender"].fillna("U").astype(str)
    df["category"] = df["category"].astype(str)
    # age vem como texto no BankSim ('0'..'6' e 'U'); desconhecido = 0
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(0).astype(int)

    le_gender = LabelEncoder()
    le_category = LabelEncoder()
    df["gender_encoded"] = le_gender.fit_transform(df["gender"])
    df["category_encoded"] = le_category.fit_transform(df["category"])

    encoders = {"gender": le_gender, "category": le_category}
    return df, encoders


def build_features(df):
    """
    Simula o fluxo online: para cada transação (em ordem de step) calcula as
    features com o estado ANTERIOR do cliente e só depois atualiza o estado.
    Retorna (X, y) com X nas colunas e ordem de FEATURES_ESTAVEIS.
    """
    df = df.sort_values("step", kind="stable").reset_index(drop=True)

    state_manager = StateManager()
    registros = []

    for tx in df.to_dict("records"):
        customer_id = tx["customer"]
        state = state_manager.get_state(customer_id)

        registros.append(compute_online_features(tx, state))

        state_manager.update_state(customer_id, tx)

    X = pd.DataFrame(registros)[FEATURES_ESTAVEIS]
    y = df["fraud"] if "fraud" in df.columns else None

    return X, y
