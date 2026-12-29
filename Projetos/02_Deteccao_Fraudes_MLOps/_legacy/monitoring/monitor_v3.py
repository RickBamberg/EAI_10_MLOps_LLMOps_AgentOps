"""
Executar: python -m src.monitoring.monitor_v3
"""
import os
import pandas as pd
from datetime import datetime
import mlflow
from sklearn.metrics import accuracy_score, precision_score, recall_score

from .drift_analysis import calculate_drift
from .alerting import evaluate_alerts

PRODUCTION_PATH = "data/production/production_logs_v2.csv"
HISTORY_PATH = "data/monitoring/monitor_history_v3.csv"


def load_production_logs():
    return pd.read_csv(PRODUCTION_PATH)

def calculate_metrics(df):
    metrics = {}

    # ======================
    # Performance (Concept Drift)
    # ======================
    if "real_label" in df.columns:
        metrics["accuracy"] = accuracy_score(df["real_label"], df["prediction"])
        metrics["precision"] = precision_score(df["real_label"], df["prediction"], zero_division=0)
        metrics["recall"] = recall_score(df["real_label"], df["prediction"], zero_division=0)
    else:
        metrics["accuracy"] = None
        metrics["precision"] = None
        metrics["recall"] = None

    # ======================
    # Operacionais
    # ======================
    metrics["fraud_rate"] = df["prediction"].mean()
    metrics["latency_mean"] = df["latency_ms"].mean()
    metrics["volume"] = len(df)

    # ======================
    # Data Drift
    # ======================
    metrics["drift_max"] = calculate_drift(df)

    return metrics


def load_history():
    if os.path.exists(HISTORY_PATH):
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame()


def save_history(metrics, alert_flag):
    row = {
        "timestamp": datetime.now(),
        **metrics,
        "alert_flag": int(alert_flag)
    }

    df_new = pd.DataFrame([row])

    os.makedirs("data/monitoring", exist_ok=True)

    if os.path.exists(HISTORY_PATH):
        df_new.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
    else:
        df_new.to_csv(HISTORY_PATH, index=False)


def log_to_mlflow(metrics, alert_flag):
    with mlflow.start_run(run_name="monitor_v3"):
        for k, v in metrics.items():
            if v is not None:
                mlflow.log_metric(k, v)

        mlflow.log_metric("alert_flag", int(alert_flag))


def main():
    df_prod = load_production_logs()

    # 🔥 Para teste de concept drift (remover depois)
    if "real_label" not in df_prod.columns:
        df_prod["real_label"] = df_prod["prediction"]

    metrics = calculate_metrics(df_prod)

    history_df = load_history()

    alert_flag = evaluate_alerts(metrics, history_df)
    
    save_history(metrics, alert_flag)

    log_to_mlflow(metrics, alert_flag)

    print("\n📊 Monitoramento registrado no MLflow")
    print(f"Accuracy: {metrics['accuracy']}")
    print(f"Drift máximo: {metrics['drift_max']}")
    print(f"Fraud rate produção: {metrics['fraud_rate']}")
    print(f"Latência média: {metrics['latency_mean']:.2f} ms")
    print(f"Volume: {metrics['volume']}")

    if alert_flag:
        print("\n⚠ ALERTA: possível degradação detectada!")
    else:
        print("\n✅ Modelo está estável.")
        
if __name__ == "__main__":
    main()
