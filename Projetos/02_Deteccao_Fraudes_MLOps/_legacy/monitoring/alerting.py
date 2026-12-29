import numpy as np
import pandas as pd
from scipy.stats import linregress

def detect_enterprise_alerts(df, window=5):

    if len(df) < window:
        return False, "Histórico insuficiente"

    recent = df.tail(window)
    acc_current = recent["accuracy"].iloc[-1]
    acc_mean = recent["accuracy"].mean()
    acc_std = recent["accuracy"].std()

    alerts = []

    # 1️⃣ Queda brusca
    if acc_current < acc_mean - 2 * acc_std:
        alerts.append("queda_brusca")

    # 2️⃣ Tendência progressiva
    x = np.arange(len(recent))
    slope, _, _, _, _ = linregress(x, recent["accuracy"])

    if slope < -0.01:
        alerts.append("tendencia_negativa")

    # 3️⃣ Instabilidade
    std_hist = df["accuracy"].std()
    if acc_std > 2 * std_hist:
        alerts.append("alta_variabilidade")

    if alerts:
        return True, alerts
    else:
        return False, []
  
def evaluate_alerts(current_metrics, history_df):

    if history_df.empty:
        return False

    alert = False

    # Só avaliar se volume mínimo atingido
    if current_metrics["volume"] < 50:
        return False

    # Accuracy
    if (
        current_metrics["accuracy"] is not None
        and "accuracy" in history_df.columns
        and len(history_df) >= 5
    ):
        recent_mean = history_df["accuracy"].tail(5).mean()

        if current_metrics["accuracy"] < recent_mean * 0.95:
            alert = True

    # Drift
    if current_metrics["drift_max"] > 0.3:
        alert = True

    # Latência
    if current_metrics["latency_mean"] > 800:
        alert = True

    return alert
