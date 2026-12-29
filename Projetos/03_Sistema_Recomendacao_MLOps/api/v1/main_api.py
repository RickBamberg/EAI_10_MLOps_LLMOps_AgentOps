"""API v1 - baseline por popularidade/regras (fallback / cold-start).
uvicorn api.v1.main:app --reload
"""
from fastapi import FastAPI
from core.schemas import RecommendationRequest, RecommendationResponse, RecommendationItem
from core.data_loader import load_transacoes
from models.v1_popularity import top_produtos_globais, top_produtos_por_categoria

app = FastAPI(title="Recomendação v1 - Popularidade")


@app.post("/recomendar", response_model=RecommendationResponse)
def recomendar(req: RecommendationRequest):
    df = load_transacoes()
    if req.categoria:
        top = top_produtos_por_categoria(df, req.categoria, req.top_k)
    else:
        top = top_produtos_globais(df, req.top_k)

    itens = [
        RecommendationItem(produto_id=str(row.produto_id), produto_nome=row.produto_nome, score=row.valor)
        for row in top.itertuples()
    ]
    return RecommendationResponse(cliente_id=req.cliente_id, recomendacoes=itens, modelo_versao="v1")
