"""
Diagnóstico rápido del pipeline de src/training/train_v2.py

Comprueba:
  1) Valores no numéricos en 'age' (p.ej. 'U' → causa del ValueError de fit).
  2) Que las features simuladas queden numéricas tras la corrección.
Uso: python utils/check_train_v2_errors.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.data.load_data import carregar_dados
from monitoring.state_manager import StateManager
from monitoring.online_features import compute_online_features
from monitoring.features_config import FEATURES_ESTAVEIS


def main():
    # 1) Causa raíz: valores no numéricos en age
    df = carregar_dados("data/raw/v2/bs140513_032310_v2.csv")
    age_raw = df["age"].astype(str).str.strip("'\"")
    no_numericos = age_raw[~age_raw.apply(
        lambda v: v.replace(".", "", 1).replace("-", "", 1).isdigit()
    )]
    n = len(no_numericos)
    print(f"[1] age no numéricos: {n}")
    if n:
        print(f"    valores únicos: {sorted(no_numericos.unique())[:10]}")
    print(f"    age no numéricos (con corrección): "
          f"{pd.to_numeric(df['age'], errors='coerce').isna().sum()}")

    # 2) Features simuladas numéricas (muestra de 20k filas, por velocidad)
    df = df.sort_values("step").head(20_000)
    df["gender"] = df["gender"].fillna("U")
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(0.0)
    df["gender_encoded"] = LabelEncoder().fit_transform(df["gender"].astype(str))
    df["category_encoded"] = LabelEncoder().fit_transform(df["category"].astype(str))

    state_manager = StateManager()
    features_list = []
    for _, row in df.iterrows():
        tx = row.to_dict()
        feats = compute_online_features(tx, state_manager.get_state(tx["customer"]))
        feats["step"] = float(tx["step"])
        features_list.append(feats)
        state_manager.update_state(tx["customer"], tx)

    X = pd.DataFrame(features_list)[FEATURES_ESTAVEIS]
    print("\n[2] X dtypes (muestra 20k):")
    print(X.dtypes.to_string())

    X_num = X.apply(pd.to_numeric, errors="coerce")
    celdas_nan = int(X_num.isna().sum().sum())
    print(f"\n[2] celdas NaN tras conversión numérica de X: {celdas_nan}")
    print("[2] RESULTADO:", "OK → X quedó numérico" if celdas_nan == 0
          else "⚠️ X aún tiene celdas no numéricas")


if __name__ == "__main__":
    main()