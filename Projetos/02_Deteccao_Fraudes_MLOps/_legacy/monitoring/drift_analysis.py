import pandas as pd
import numpy as np
import mlflow

def calculate_psi(expected, actual, bins=10):

    expected = np.array(expected)
    actual = np.array(actual)

    breakpoints = np.percentile(expected, np.arange(0, 101, 100/bins))

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    expected_percents = expected_counts / len(expected)
    actual_percents = actual_counts / len(actual)

    psi = np.sum(
        (actual_percents - expected_percents) *
        np.log((actual_percents + 1e-6) / (expected_percents + 1e-6))
    )

    return psi


def run_drift_analysis():

    reference = pd.read_csv("artifacts/model_v2/reference_features_v2.csv")
    production = pd.read_csv("data/production/production_logs_v2.csv")

    features = reference.columns

    mlflow.set_experiment("Fraud_Monitoring_v2")

    with mlflow.start_run(run_name="drift_check"):

        for col in features:
            psi = calculate_psi(reference[col], production[col])
            mlflow.log_metric(f"psi_{col}", psi)

            print(f"{col} -> PSI: {psi:.4f}")

        print("Drift analysis completed.")
        
def calculate_drift(production_df):

    reference = pd.read_csv("artifacts/model_v2/reference_features_v2.csv")

    psi_values = []

    for col in reference.columns:
        if col in production_df.columns:
            psi = calculate_psi(reference[col], production_df[col])
            psi_values.append(psi)

    if len(psi_values) == 0:
        return 0.0

    return max(psi_values)

if __name__ == "__main__":
    run_drift_analysis()
