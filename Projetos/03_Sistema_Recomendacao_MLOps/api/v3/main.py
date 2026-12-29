"""API v3 - Híbrido (CF + content-based) com explicação via LLM."""
from fastapi import APIRouter
from core.schemas import RecommendationRequest, RecommendationResponse, RecommendationItem
from core.data_loader import load_transacoes
from models.v2_collaborative import CollaborativeRecommender
from models.v3_hybrid import HybridRecommender
from models.v1_popularity import top_produtos_globais, top_produtos_por_categoria
from llm.deepseek_client import DeepSeekClient
from llm.explainer import anexar_explicacoes

router = APIRouter(prefix="/v3", tags=["v3 - Híbrido + LLM"])

_df_transacoes = load_transacoes()

_cf_model = CollaborativeRecommender(alpha=40.0)
_cf_model.fit(_df_transacoes)

_hybrid = HybridRecommender(cf_model=_cf_model, peso_cf=0.5)
_hybrid.fit_content(_df_transacoes[["produto_id", "produto_nome", "categoria"]])

_llm_client = DeepSeekClient()

_produto_nome_by_id = (
    _df_transacoes.drop_duplicates(subset=["produto_id"])
    .set_index("produto_id")["produto_nome"].to_dict()
)

_produto_categoria_by_id = (
    _df_transacoes.drop_duplicates(subset=["produto_id"])
    .set_index("produto_id")["categoria"].to_dict()
)

MAX_POR_CATEGORIA = 2


@router.post("/recomendar", response_model=RecommendationResponse)
def recomendar(req: RecommendationRequest):
    historico_cliente = _df_transacoes[_df_transacoes["cliente_id"] == req.cliente_id]
    produtos_comprados = historico_cliente["produto_id"].tolist()

    if produtos_comprados:
        # 1) Pede candidatos ao híbrido (pool maior)
        recs = _hybrid.recomendar(req.cliente_id, produtos_comprados, top_k=req.top_k * 5)

        MAX_POR_CATEGORIA = 2  # no máx. 2 itens da mesma categoria no resultado

        # 2) Prepara os sets de exclusão
        nomes_ja_comprados = set(historico_cliente["produto_nome"].unique())
        ids_ja_comprados = set(historico_cliente["produto_id"].astype(str))

        # 3) Loop principal: filtra + dedupe + diversifica por categoria
        vistos = set()
        itens_dict = []
        contagem_categoria = {}
        for r in recs:
            pid = str(r["produto_id"])
            nome = _produto_nome_by_id.get(r["produto_id"], "Desconhecido")
            categoria = _produto_categoria_by_id.get(r["produto_id"], "Desconhecida")

            if pid in ids_ja_comprados:
                continue
            if nome in nomes_ja_comprados:
                continue
            if nome in vistos:
                continue
            if contagem_categoria.get(categoria, 0) >= MAX_POR_CATEGORIA:
                continue

            vistos.add(nome)
            contagem_categoria[categoria] = contagem_categoria.get(categoria, 0) + 1
            itens_dict.append({
                "produto_id": pid,
                "produto_nome": nome,
                "score": r["score"],
            })
            if len(itens_dict) == req.top_k:
                break

        # 4) FALLBACK: se o filtro deixou menos que top_k, completa com popularidade
        if len(itens_dict) < req.top_k:
            faltam = req.top_k - len(itens_dict)
            top_pop = top_produtos_globais(_df_transacoes, faltam * 3)
            ids_atuais = {i["produto_id"] for i in itens_dict}
            for row in top_pop.itertuples():
                pid = str(row.produto_id)
                nome = row.produto_nome
                if pid in ids_atuais:
                    continue
                if pid in ids_ja_comprados:
                    continue
                if nome in nomes_ja_comprados:
                    continue
                if nome in vistos:
                    continue
                itens_dict.append({
                    "produto_id": pid,
                    "produto_nome": nome,
                    "score": float(row.valor),
                })
                ids_atuais.add(pid)
                vistos.add(nome)
                if len(itens_dict) == req.top_k:
                    break

        # 5) Agora sim, o LLM só roda nos itens que sobreviveram
        cliente_contexto = {"produtos_comprados_nomes": historico_cliente["produto_nome"].unique().tolist()}
        itens_dict = anexar_explicacoes(itens_dict, cliente_contexto, _llm_client)
        versao = "v3"
    else:
        # Cold-start: sem histórico -> fallback pra popularidade, sem explicação LLM
        if req.categoria:
            top = top_produtos_por_categoria(_df_transacoes, req.categoria, req.top_k)
        else:
            top = top_produtos_globais(_df_transacoes, req.top_k)
            
        itens_dict = [
            {"produto_id": str(row.produto_id), "produto_nome": row.produto_nome, "score": row.valor, "explicacao": None}
            for row in top.itertuples()
        ]
        versao = "v1-fallback-coldstart"

    itens = [RecommendationItem(**item) for item in itens_dict]
    return RecommendationResponse(cliente_id=req.cliente_id, recomendacoes=itens, modelo_versao=versao)
