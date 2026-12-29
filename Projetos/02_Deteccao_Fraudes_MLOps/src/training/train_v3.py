"""
Treinamento do Modelo v3 com simulação online + MLflow
(evolução da v2: features calculadas em sequência, com a mesma lógica da API)
Execução: python -m src.training.train_v3
"""

import os
import time
from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data.load_data import carregar_dados
from monitoring.state_manager import StateManager
from monitoring.online_features import compute_online_features
from monitoring.features_config import FEATURES_ESTAVEIS

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_VERSION = "v3"
MODEL_DIR = "artifacts/model_v3"
BASE_PATH = "monitoring/baseline/"
BASELINE_PATH = os.path.join(BASE_PATH, "baseline_v3.json")
REFERENCE_SAMPLE_SIZE = 50_000  # linhas do X_train guardadas para o PSI/KS


# ============================================
# BASELINE COMPLETO
# ============================================

def salvar_baseline_monitoring(X_train, y_train, model):

    baseline = {
        "created_at": datetime.now().isoformat(),
        "model_version": MODEL_VERSION,
        "features": {},
        "target": {
            "fraud_rate": float(y_train.mean())
        },
        "predictions": {}
    }

    # Estatísticas das features
    for col in FEATURES_ESTAVEIS:
        baseline["features"][col] = {
            "mean": float(X_train[col].mean()),
            "std": float(X_train[col].std()),
            "q25": float(X_train[col].quantile(0.25)),
            "q75": float(X_train[col].quantile(0.75))
        }

    # Estatísticas das predições no treino
    y_proba = model.predict_proba(X_train)[:, 1]

    baseline["predictions"] = {
        "mean_proba": float(y_proba.mean()),
        "std_proba": float(y_proba.std()),
        "fraud_pred_rate": float((y_proba >= 0.5).mean()),
        "q10": float(np.percentile(y_proba, 10)),
        "q50": float(np.percentile(y_proba, 50)),
        "q90": float(np.percentile(y_proba, 90))
    }

    os.makedirs(BASE_PATH, exist_ok=True)

    with open(BASELINE_PATH, "w") as f:
        json.dump(baseline, f, indent=4)

    mlflow.log_artifact(BASELINE_PATH, artifact_path="monitoring")

    print("✅ Baseline salvo e logado no MLflow.")


# ============================================
# TREINO PRINCIPAL
# ============================================

def train():

    df = carregar_dados("data/raw/v2/bs140513_032310_v2.csv")

    df = df.sort_values("step")

    # =============================
    # ENCODERS
    # =============================

    le_gender = LabelEncoder()
    le_category = LabelEncoder()

    df["gender"] = df["gender"].fillna("U")
    df["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(0).astype(int)

    df["gender_encoded"] = le_gender.fit_transform(df["gender"].astype(str))
    df["category_encoded"] = le_category.fit_transform(df["category"].astype(str))

    encoders = {
        "gender": le_gender,
        "category": le_category
    }

    # =============================
    # SIMULAÇÃO ONLINE (MESMA LÓGICA DA API)
    # =============================

    state_manager = StateManager()
    features_list = []

    for _, row in df.iterrows():

        transaction = row.to_dict()
        customer_id = transaction["customer"]

        state = state_manager.get_state(customer_id)

        features = compute_online_features(transaction, state)
        features_list.append(features)

        state_manager.update_state(customer_id, transaction)

    X = pd.DataFrame(features_list)[FEATURES_ESTAVEIS]
    y = df["fraud"]

    print(f"X: {X.shape} | fraudes: {int(y.sum())} ({y.mean():.2%})")

    # =============================
    # SPLIT
    # =============================

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # =============================
    # MLflow
    # =============================

    mlflow.set_tracking_uri(f"file:///{str(PROJECT_ROOT / 'mlruns').replace(os.sep, '/')}")
    mlflow.set_experiment("Fraud_Detection_v3_local")
    mlflow.end_run()

    with mlflow.start_run(run_name="rf_v3_online_simulation"):

        mlflow.set_tag("project", "fraud_detection")
        mlflow.set_tag("model_family", "RandomForest")
        mlflow.set_tag("feature_engineering", "online_simulation")
        mlflow.set_tag("version", MODEL_VERSION)

        params = {
            "n_estimators": 200,
            "max_depth": 10,
            "random_state": 42,
            "n_jobs": -1
        }

        mlflow.log_params(params)
        mlflow.log_param("n_features", X_train.shape[1])

        start = time.time()

        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        end = time.time()

        # =============================
        # MÉTRICAS
        # =============================

        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)

        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("pr_auc", pr_auc)
        mlflow.log_metric("train_time_sec", end - start)

        print(f"Precision {precision:.4f} | Recall {recall:.4f} | F1 {f1:.4f} | "
              f"ROC-AUC {roc_auc:.4f} | PR-AUC {pr_auc:.4f}")

        # =============================
        # ARTEFATOS
        # =============================

        os.makedirs(MODEL_DIR, exist_ok=True)

        model_path = os.path.join(MODEL_DIR, "model_v3.pkl")
        encoder_path = os.path.join(MODEL_DIR, "encoders_v3.pkl")

        joblib.dump(model, model_path)
        joblib.dump(encoders, encoder_path)

        mlflow.log_artifact(model_path, artifact_path="model_artifacts")
        mlflow.log_artifact(encoder_path, artifact_path="model_artifacts")

        mlflow.sklearn.log_model(model, name="model", serialization_format="pickle")

        # =============================
        # BASELINE
        # =============================

        salvar_baseline_monitoring(X_train, y_train, model)

        # =============================
        # AMOSTRA DE REFERÊNCIA (PSI/KS do monitoring/monitor.py)
        # =============================

        ref_path = os.path.join(MODEL_DIR, "reference_features_v3.csv")
        X_train.sample(n=min(REFERENCE_SAMPLE_SIZE, len(X_train)), random_state=42) \
               .to_csv(ref_path, index=False)
        mlflow.log_artifact(ref_path, artifact_path="reference_data")

        print(f"✅ Amostra de referência salva: {ref_path}")
        print("🚀 Treino v3 completo com MLflow + Baseline + Encoders + Referência.")


if __name__ == "__main__":
    train()
