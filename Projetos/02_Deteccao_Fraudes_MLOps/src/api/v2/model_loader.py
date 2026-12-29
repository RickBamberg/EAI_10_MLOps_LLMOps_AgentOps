# src/api/v2/model_loader.py
"""
Carrega o modelo e os encoders da v2 (gerados por src/models/v2/train.py).
Não existe fallback para modelo dummy: se faltar artefato, a API não sobe.
"""
from pathlib import Path

import joblib

from monitoring.features_config import FEATURES_ESTAVEIS

# src/api/v2/model_loader.py -> parents[3] = raiz do projeto
BASE_DIR = Path(__file__).resolve().parents[3]
ARTIFACT_DIR = BASE_DIR / "artifacts" / "model_v2"

MODEL_PATH = ARTIFACT_DIR / "model_v2.pkl"
ENCODERS_PATH = ARTIFACT_DIR / "encoders_v2.pkl"


def load_artifacts():
    """Retorna (model, encoders). Levanta erro se algo estiver faltando ou inconsistente."""

    print("📦 Carregando modelo e encoders v2...")

    for path in (MODEL_PATH, ENCODERS_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Artefato não encontrado: {path}\n"
                f"Rode o treino: python -m src.models.v2.train"
            )

    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)

    if model.n_features_in_ != len(FEATURES_ESTAVEIS):
        raise RuntimeError(
            f"Modelo espera {model.n_features_in_} features, "
            f"mas FEATURES_ESTAVEIS tem {len(FEATURES_ESTAVEIS)}."
        )

    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != list(FEATURES_ESTAVEIS):
        raise RuntimeError(
            "Ordem/nomes das features do modelo diferem de FEATURES_ESTAVEIS:\n"
            f"  modelo: {list(model.feature_names_in_)}\n"
            f"  config: {list(FEATURES_ESTAVEIS)}"
        )

    print(f"   ✅ Modelo v2 carregado ({model.n_features_in_} features): {MODEL_PATH.name}")
    return model, encoders
