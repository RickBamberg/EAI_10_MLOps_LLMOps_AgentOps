"""API v2 - Collaborative Filtering (ALS)."""
from fastapi import APIRouter
from core.schemas import RecommendationRequest, RecommendationResponse, RecommendationItem
from core.data_loader import load_transacoes
from models.v2_collaborative import CollaborativeRecommender
from models.v1_popularity import top_produtos_globais, top_produtos_por_categoria

router = APIRouter(prefix="/v2", tags=["v2 - ALS"])

_df_transacoes = load_transacoes()
_model = CollaborativeRecommender(alpha=40.0)
_model.fit(_df_transacoes)

_produto_nome_by_id = (
    _df_transacoes.drop_duplicates(subset=["produto_id"])
    .set_index("produto_id")["produto_nome"]
    .to_dict()
)


@router.post("/recomendar", response_model=RecommendationResponse)
def recomendar(req: RecommendationRequest):
    recs = _model.recomendar(req.cliente_id, req.top_k)

    if recs:
        itens = [
            RecommendationItem(
                produto_id=str(r["produto_id"]),
                produto_nome=_produto_nome_by_id.get(r["produto_id"], "Desconhecido"),
                score=r["score"],
            )
            for r in recs
        ]
        versao = "v2"
    else:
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
        versao = "v1-fallback-coldstart"

    return RecommendationResponse(
        cliente_id=req.cliente_id,
        recomendacoes=itens,
        modelo_versao=versao,
    )
