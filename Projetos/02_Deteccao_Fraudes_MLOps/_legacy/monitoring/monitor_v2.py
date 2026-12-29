"""
Monitoramento do modelo v2 com MLflow
Executar periodicamente (cron, scheduler, etc.)

Executar: python -m src.monitoring.monitor_v2
"""

import pandas as pd
import numpy as np
import os
import mlflow
from datetime import datetime

REFERENCE_PATH = "artifacts/model_v2/reference_features_v2.csv"
PRODUCTION_PATH = "data/production/production_logs_v2.csv"

DRIFT_THRESHOLD = 0.2


def compute_data_drift(reference_df, production_df):
    drift_values = []

    for col in reference_df.columns:
        if col in production_df.columns:
            ref_mean = reference_df[col].mean()
            prod_mean = production_df[col].mean()

            if ref_mean == 0:
                continue

            drift = abs(prod_mean - ref_mean) / abs(ref_mean)
            drift_values.append(drift)

    if len(drift_values) == 0:
        return 0

    return max(drift_values)


def run_monitor():

    if not os.path.exists(PRODUCTION_PATH):
        print("Nenhum log de produção encontrado.")
        return

    reference_df = pd.read_csv(REFERENCE_PATH)
    production_df = pd.read_csv(PRODUCTION_PATH)

    data_drift_max = compute_data_drift(reference_df, production_df)
    fraud_rate = production_df["prediction"].mean()
    latency_avg = production_df["latency_ms"].mean()
    volume = len(production_df)

    mlflow.set_experiment("Fraud_Detection_v2_Monitoring")

    with mlflow.start_run(run_name=f"monitor_{datetime.now()}"):

        mlflow.set_tag("monitoring", "true")
        mlflow.set_tag("model_version", "v2")

        mlflow.log_metric("data_drift_max", data_drift_max)
        mlflow.log_metric("fraud_rate_production", fraud_rate)
        mlflow.log_metric("latency_avg_ms", latency_avg)
        mlflow.log_metric("prediction_volume", volume)

        print("📊 Monitoramento registrado no MLflow")
        print(f"Drift máximo: {data_drift_max:.4f}")
        print(f"Fraud rate produção: {fraud_rate:.4f}")
        print(f"Latência média: {latency_avg:.2f} ms")
        print(f"Volume: {volume}")


if __name__ == "__main__":
    run_monitor()
