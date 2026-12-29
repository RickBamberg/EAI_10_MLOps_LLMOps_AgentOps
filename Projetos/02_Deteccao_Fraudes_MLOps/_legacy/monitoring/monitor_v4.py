import os
import pandas as pd
from datetime import datetime
import mlflow
from sklearn.metrics import accuracy_score, precision_score, recall_score

from .drift_analysis import calculate_drift
from .alerting import detect_enterprise_alerts

PRODUCTION_PATH = "data/production/production_logs_v2.csv"
HISTORY_PATH = "data/monitoring/monitor_history_v4.csv"

# ======================
# Carregamento
# ======================
def load_production_logs():
    return pd.read_csv(PRODUCTION_PATH)

def load_history():
    if os.path.exists(HISTORY_PATH):
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame()

# ======================
# Métricas
# ======================
def calculate_metrics(df):
    metrics = {}

    # Performance (Concept Drift)
    if "real_label" in df.columns:
        metrics["accuracy"] = accuracy_score(df["real_label"], df["prediction"])
        metrics["precision"] = precision_score(df["real_label"], df["prediction"], zero_division=0)
        metrics["recall"] = recall_score(df["real_label"], df["prediction"], zero_division=0)
    else:
        metrics["accuracy"] = None
        metrics["precision"] = None
        metrics["recall"] = None

    # Operacionais
    metrics["fraud_rate"] = df["prediction"].mean()
    metrics["latency_mean"] = df["latency_ms"].mean()
    metrics["volume"] = len(df)

    # Data Drift
    metrics["drift_max"] = calculate_drift(df)

    return metrics

# ======================
# Persistência
# ======================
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
    with mlflow.start_run(run_name="monitor_v4"):
        for k, v in metrics.items():
            if v is not None:
                mlflow.log_metric(k, v)

        mlflow.log_metric("alert_flag", int(alert_flag))

# ======================
# MAIN
# ======================
def main():
    # 1️⃣ Carrega produção
    df_prod = load_production_logs()

    # 🔥 Somente para testes (remover em produção real)
    if "real_label" not in df_prod.columns:
        df_prod["real_label"] = df_prod["prediction"]

    # 2️⃣ Calcula métricas atuais
    metrics = calculate_metrics(df_prod)

    # 3️⃣ Carrega histórico
    history_df = load_history()

    # 4️⃣ Cria linha atual temporária (sem salvar ainda)
    current_row = pd.DataFrame([{
        "timestamp": datetime.now(),
        **metrics,
        "alert_flag": 0
    }])

    if not history_df.empty:
        history_extended = pd.concat([history_df, current_row], ignore_index=True)
    else:
        history_extended = current_row

    # 5️⃣ Detecta alertas enterprise
    alerts = detect_enterprise_alerts(history_extended)

    alert_flag = int(len(alerts) > 0)

    # 6️⃣ Salva histórico definitivo
    save_history(metrics, alert_flag)

    # 7️⃣ Loga no MLflow
    log_to_mlflow(metrics, alert_flag)

    # ======================
    # OUTPUT
    # ======================
    print("\n📊 Monitoramento registrado no MLflow")
    print(f"Accuracy: {metrics['accuracy']}")
    print(f"Drift máximo: {metrics['drift_max']}")
    print(f"Fraud rate produção: {metrics['fraud_rate']}")
    print(f"Latência média: {metrics['latency_mean']:.2f} ms")
    print(f"Volume: {metrics['volume']}")

    if alert_flag:
        print("\n⚠ ALERTA ENTERPRISE DETECTADO:")
        for a in alerts:
            print(f" - {a}")
    else:
        print("\n✅ Modelo saudável (monitor enterprise)")

if __name__ == "__main__":
    main()
