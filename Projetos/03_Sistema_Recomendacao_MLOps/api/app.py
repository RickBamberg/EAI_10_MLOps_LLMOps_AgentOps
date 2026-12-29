"""App único que expõe v1, v2 e v3 sob o mesmo serviço.

uvicorn api.app:app --reload
"""
from fastapi import FastAPI

from api.v1.main import router as v1_router
from api.v2.main import router as v2_router
from api.v3.main import router as v3_router

app = FastAPI(
    title="Sistema de Recomendação - MLOps",
    description="v1 (popularidade) | v2 (ALS) | v3 (híbrido + LLM)",
    version="3.0.0",
)

app.include_router(v1_router)
app.include_router(v2_router)
app.include_router(v3_router)


@app.get("/", tags=["meta"])
def root():
    return {
        "servico": "Sistema de Recomendação",
        "versoes_disponiveis": ["/v1", "/v2", "/v3"],
        "docs": "/docs",
    }


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}


@app.get("/model-info", tags=["meta"])
def model_info():
    return {
        "versao_atual": "v3",
        "componentes": ["CF-ALS", "content-TFIDF", "LLM-DeepSeek"],
        "max_por_categoria": 2,
    }
