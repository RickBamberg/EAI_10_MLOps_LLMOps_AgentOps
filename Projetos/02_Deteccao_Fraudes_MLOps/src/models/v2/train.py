"""
Treinamento do Modelo v2 com MLflow

v2 = RandomForest (max_depth=15, min_samples_leaf=5) sobre as 12 features estáveis,
calculadas pela simulação do histórico do cliente (src/features/v2/build_features.py).
Gera também o CSV de referência e o baseline de monitoramento da v2.

Execução (da raiz do projeto): python -m src.models.v2.train
"""

import os
import time
from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, confusion_matrix
)
from sklearn.model_selection import train_test_split

from src.data.load_data import carregar_dados
from src.features.v2.build_features import preparar, build_features
from monitoring.features_config import FEATURES_ESTAVEIS

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_VERSION = "v2"
ARTIFACT_PATH = "artifacts/model_v2/"
BASELINE_PATH = "monitoring/baseline/baseline_v2.json"
REFERENCE_PATH = os.path.join(ARTIFACT_PATH, "reference_features_v2.csv")
REFERENCE_SAMPLE_SIZE = 50_000  # linhas do X_train guardadas como referência (PSI/KS)


def salvar_baseline_monitoring(X_train, y_train, model, output_path=BASELINE_PATH):
    """Salva baseline de monitoramento (estatísticas das features e das predições)"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    baseline = {
        'created_at': datetime.now().isoformat(),
        'model_version': MODEL_VERSION,
        'features': {},
        'target': {'fraud_rate': float(y_train.mean())},
        'predictions': {}
    }

    for col in FEATURES_ESTAVEIS:
        baseline['features'][col] = {
            'mean': float(X_train[col].mean()),
            'std': float(X_train[col].std()),
            'q25': float(X_train[col].quantile(0.25)),
            'q75': float(X_train[col].quantile(0.75))
        }

    y_pred_proba = model.predict_proba(X_train)[:, 1]
    baseline['predictions'] = {
        'mean_proba': float(y_pred_proba.mean()),
        'std_proba': float(y_pred_proba.std()),
        'fraud_pred_rate': float((y_pred_proba >= 0.5).mean()),
        'q10': float(np.percentile(y_pred_proba, 10)),
        'q50': float(np.percentile(y_pred_proba, 50)),
        'q90': float(np.percentile(y_pred_proba, 90))
    }

    with open(output_path, 'w') as f:
        json.dump(baseline, f, indent=2)

    mlflow.log_artifact(output_path, artifact_path="monitoring")
    print(f"✅ Baseline salvo: {output_path}")


def train():
    os.makedirs(ARTIFACT_PATH, exist_ok=True)

    # 1. Carregar dados
    df = carregar_dados("data/raw/v2/bs140513_032310_v2.csv")

    # 2. Features: encoders + simulação do histórico do cliente
    df, encoders = preparar(df)
    print("⏳ Simulando o histórico dos clientes (alguns minutos)...")
    X, y = build_features(df)
    print(f"✅ Features: {X.shape} | fraudes: {int(y.sum())} ({y.mean():.2%})")

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 4. Parâmetros do modelo
    threshold = 0.5
    params = {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_leaf": 5,
        "random_state": 42,
        "n_jobs": -1
    }

    mlflow.set_tracking_uri(f"file:///{str(PROJECT_ROOT / 'mlruns').replace(os.sep, '/')}")
    mlflow.set_experiment("Fraud_Detection_v2_local")
    mlflow.end_run()

    # 5. MLflow
    with mlflow.start_run(run_name="rf_v2_final"):

        # Identidade da run
        mlflow.set_tag("project", "fraud_detection")
        mlflow.set_tag("model_family", "RandomForest")
        mlflow.set_tag("experiment_type", "baseline")
        mlflow.set_tag("feature_engineering", "online_simulation")
        mlflow.set_tag("version", MODEL_VERSION)
        mlflow.set_tag("author", "Carlos")

        # Parâmetros
        mlflow.log_params(params)
        mlflow.log_param("n_features", X_train.shape[1])
        mlflow.log_param("threshold", threshold)

        # Treinamento
        start = time.time()
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        print("✅ Treinou o modelo")

        # Avaliação
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)
        tempo = time.time() - start

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)

        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("roc_auc", roc)
        mlflow.log_metric("pr_auc", pr_auc)
        mlflow.log_metric("tempo", tempo)
        mlflow.log_metric("fraud_rate_pred", y_pred.mean())
        mlflow.log_metric("fraud_rate_true", y_test.mean())

        print(f"Precision {precision:.4f} | Recall {recall:.4f} | F1 {f1:.4f} | "
              f"ROC-AUC {roc:.4f} | PR-AUC {pr_auc:.4f}")

        # Para servir uma transação por vez, um único thread é mais rápido
        model.set_params(n_jobs=1)

        # Artefatos
        model_path = os.path.join(ARTIFACT_PATH, "model_v2.pkl")
        encoder_path = os.path.join(ARTIFACT_PATH, "encoders_v2.pkl")
        joblib.dump(model, model_path)
        joblib.dump(encoders, encoder_path)

        mlflow.log_artifact(model_path, artifact_path="model_artifacts")
        mlflow.log_artifact(encoder_path, artifact_path="model_artifacts")
        mlflow.sklearn.log_model(model, name="model", serialization_format="pickle")
        print("✅ Salvou modelo e encoders")

        # Referência para monitoramento (PSI/KS)
        X_train.sample(n=min(REFERENCE_SAMPLE_SIZE, len(X_train)), random_state=42) \
               .to_csv(REFERENCE_PATH, index=False)
        mlflow.log_artifact(REFERENCE_PATH, artifact_path="reference_data")
        print(f"✅ Referência salva: {REFERENCE_PATH}")

        # Baseline para monitoramento
        salvar_baseline_monitoring(X_train, y_train, model)

        # Matriz de confusão
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        fig.tight_layout()
        cm_path = os.path.join(ARTIFACT_PATH, "confusion_matrix.png")
        fig.savefig(cm_path)
        plt.close(fig)
        mlflow.log_artifact(cm_path, artifact_path="plots")

        print("🚀 Treino v2 completo: run registrada no MLflow")


if __name__ == "__main__":
    train()
