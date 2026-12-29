"""Camada de explicação: conecta o resultado do HybridRecommender (v3)
ao DeepSeekClient. Se a chamada ao LLM falhar (sem API key, rate limit,
etc.), cai num fallback simples baseado em regra, pra não quebrar a API.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm.deepseek_client import DeepSeekClient


def anexar_explicacoes(recomendacoes: list, cliente_contexto: dict,
                       client: DeepSeekClient, max_workers: int = 5) -> list:
    """
    Gera explicações em paralelo (uma thread por item), mas com fallback
    por item: se o LLM falhar para um produto, os outros continuam e o
    request não cai.
    """
    def gerar(idx_item):
        idx, item = idx_item
        try:
            exp = client.explicar_recomendacao(cliente_contexto, item)
        except Exception as e:
            print(f"[explainer] falha ao explicar produto {item.get('produto_id')}: {e}")
            exp = _fallback_explicacao(cliente_contexto, item)
        return idx, exp

    resultados = [None] * len(recomendacoes)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futuros = [ex.submit(gerar, (i, item)) for i, item in enumerate(recomendacoes)]
        for fut in as_completed(futuros):
            idx, exp = fut.result()
            resultados[idx] = exp

    for item, exp in zip(recomendacoes, resultados):
        item["explicacao"] = exp

    return recomendacoes


def _fallback_explicacao(cliente_contexto: dict, produto: dict) -> str:
    nomes = cliente_contexto.get("produtos_comprados_nomes", [])
    if nomes:
        return f"Recomendado com base no histórico de compras do cliente ({', '.join(nomes)})."
    return "Recomendado com base em produtos populares e similares ao perfil do cliente."
