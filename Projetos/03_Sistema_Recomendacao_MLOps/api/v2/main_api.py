"""API v2 - collaborative filtering (ALS).

Faz fallback para popularidade (v1) quando o cliente não tem histórico
suficiente (cold-start) -- o modelo ALS não consegue recomendar para
quem não apareceu no treino.

uvicorn api.v2.main:app --reload
"""
from fastapi import FastAPI
from core.schemas import RecommendationRequest, RecommendationResponse, RecommendationItem
from core.data_loader import load_transacoes
from models.v2_collaborative import CollaborativeRecommender
from models.v1_popularity import top_produtos_globais, top_produtos_por_categoria

app = FastAPI(title="Recomendação v2 - Collaborative Filtering (ALS)")

_df_transacoes = load_transacoes()
_model = CollaborativeRecommender(alpha=40.0)
_model.fit(_df_transacoes)

# Mapa produto_id -> produto_nome para enriquecer a resposta do ALS
# (o modelo só conhece IDs, não os nomes)
_produto_nome_by_id = (
    _df_transacoes.drop_duplicates(subset=["produto_id"])
    .set_index("produto_id")["produto_nome"]
    .to_dict()
)


@app.post("/recomendar", response_model=RecommendationResponse)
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
        # Cold-start: cliente sem histórico -> cai para popularidade (v1)
        if req.categoria:
            top = top_produtos_por_categoria(_df_transacoes, req.categoria, req.top_k)
        else:
            top = top_produtos_globais(_df_transacoes, req.top_k)
        itens = [
            RecommendationItem(produto_id=str(row.produto_id), produto_nome=row.produto_nome, score=row.valor)
            for row in top.itertuples()
        ]
        versao = "v1-fallback-coldstart"

    return RecommendationResponse(cliente_id=req.cliente_id, recomendacoes=itens, modelo_versao=versao)
