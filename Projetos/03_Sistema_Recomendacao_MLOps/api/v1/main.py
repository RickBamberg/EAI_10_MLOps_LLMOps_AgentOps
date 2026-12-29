"""API v1 - Baseline: popularidade."""
from fastapi import APIRouter
from core.schemas import RecommendationRequest, RecommendationResponse, RecommendationItem
from core.data_loader import load_transacoes
from models.v1_popularity import top_produtos_globais, top_produtos_por_categoria

router = APIRouter(prefix="/v1", tags=["v1 - Popularidade"])

_df_transacoes = load_transacoes()


@router.post("/recomendar", response_model=RecommendationResponse)
def recomendar(req: RecommendationRequest):
    if req.categoria:
        top = top_produtos_por_categoria(_df_transacoes, req.categoria, req.top_k)
    else:
        top = top_produtos_globais(_df_transacoes, req.top_k)

    itens = [
        RecommendationItem(
            produto_id=str(row.produto_id),
            produto_nome=row.produto_nome,
            score=float(row.valor),
            explicacao=None,
        )
        for row in top.itertuples()
    ]
    return RecommendationResponse(
        cliente_id=req.cliente_id,
        recomendacoes=itens,
        modelo_versao="v1",
    )
