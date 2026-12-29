"""
config_cl.py - Configuração por Ambiente

no CMD   
  set APP_ENV=production

Uso:
  Desenvolvimento : APP_ENV=development  (default)
  Testes          : APP_ENV=testing
  Produção        : APP_ENV=production

Basta definir a variável de ambiente APP_ENV antes de rodar:
  Linux/Mac : export APP_ENV=production
  Windows   : set APP_ENV=production
  Docker    : ENV APP_ENV=production
"""

import os


class Config:
    """Configurações base compartilhadas por todos os ambientes"""
    APP_NAME        = "Fraud Detection API"
    APP_VERSION     = "2.0"
    MODEL_VERSION   = "v2"
    N_FEATURES      = 12
    THRESHOLD       = 0.5

    # Paths base (relativos à raiz do projeto)
    ARTIFACT_PATH   = "artifacts/model_v2/"
    MODEL_PATH      = "artifacts/model_v2/model.pkl"
    LOG_PATH        = "monitoring/logs/prediction_log.csv"
    BASELINE_PATH   = "monitoring/baseline/baseline_stats.json"
    RAW_DATA_PATH   = "data/raw/v2/bs140513_032310_v2.csv"
    REFERENCE_PATH  = "artifacts/model_v2/reference_features_v2.csv"

    # MLflow
    MLFLOW_EXPERIMENT = "Fraud_Detection_v2"
    MLFLOW_RUN_NAME   = "rf_v2_final"


class DevelopmentConfig(Config):
    DEBUG           = True
    TESTING         = False

    IP_HOST         = "localhost"
    PORT_HOST       = 8000
    URL_MAIN        = f"http://{IP_HOST}:{PORT_HOST}/"

    # MLflow local
    MLFLOW_TRACKING_URI = "http://localhost:5000"

    # Banco / Storage local
    DB_URI          = "sqlite:///dev_fraud.db"


class TestingConfig(Config):
    DEBUG           = True
    TESTING         = True

    IP_HOST         = "localhost"
    PORT_HOST       = 8001
    URL_MAIN        = f"http://{IP_HOST}:{PORT_HOST}/"

    MLFLOW_TRACKING_URI = "http://localhost:5000"

    # Banco de testes (isolado, não polui dev)
    DB_URI          = "sqlite:///test_fraud.db"

    # Dados reduzidos para rodar rápido em CI
    RAW_DATA_PATH   = "data/raw/v2/sample_test.csv"


class ProductionConfig(Config):
    DEBUG           = False
    TESTING         = False

    IP_HOST         = os.getenv("PROD_IP_HOST", "0.0.0.0")
    PORT_HOST       = int(os.getenv("PROD_PORT_HOST", 8080))
    URL_MAIN        = f"http://{IP_HOST}:{PORT_HOST}/"

    # MLflow remoto (servidor dedicado em produção)
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")

    # Banco de produção via variável de ambiente (nunca hardcode!)
    DB_URI          = os.getenv("DATABASE_URL", "postgresql://user:pass@db-host/fraud_prod")

    # Paths podem apontar para storage remoto (S3, GCS, etc.)
    MODEL_PATH      = os.getenv("MODEL_PATH", "artifacts/model_v2/model.pkl")
    LOG_PATH        = os.getenv("LOG_PATH",   "monitoring/logs/prediction_log.csv")


# ─── Mapa de ambientes ──────────────────────────────────────────────────────

app_config = {
    "development": DevelopmentConfig(),
    "testing":     TestingConfig(),
    "production":  ProductionConfig(),
}

# ─── Seleção automática via variável de ambiente ─────────────────────────────

_env = os.getenv("APP_ENV", "development").lower()

if _env not in app_config:
    raise ValueError(
        f"APP_ENV='{_env}' inválido. "
        f"Valores aceitos: {list(app_config.keys())}"
    )

active_config = app_config[_env]

print(f"⚙️  Ambiente ativo: [{_env.upper()}]  |  Host: {active_config.IP_HOST}:{active_config.PORT_HOST}")
