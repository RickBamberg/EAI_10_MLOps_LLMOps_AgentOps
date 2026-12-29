"""Monitoramento de drift: compara a distribuição de categorias recomendadas
num período baseline vs um período atual, usando PSI (Population Stability
Index) -- mesma lógica usada em deteccao-fraudes-mlops, aqui aplicada às
recomendações do sistema em vez de aos scores de fraude.

PSI < 0.1  -> sem drift relevante
PSI 0.1-0.25 -> drift moderado, monitorar
PSI > 0.25 -> drift significativo, considerar retreinar
"""
import numpy as np
import pandas as pd


def calcular_psi(distribuicao_baseline: pd.Series, distribuicao_atual: pd.Series, epsilon: float = 1e-4) -> float:
    """
    distribuicao_baseline / distribuicao_atual: Series com proporção (0-1)
    por categoria, mesmo índice (categorias) nos dois.
    """
    categorias = distribuicao_baseline.index.union(distribuicao_atual.index)
    base = distribuicao_baseline.reindex(categorias, fill_value=0) + epsilon
    atual = distribuicao_atual.reindex(categorias, fill_value=0) + epsilon

    psi_por_categoria = (atual - base) * np.log(atual / base)
    return float(psi_por_categoria.sum())


def distribuicao_categorias_recomendadas(recomendacoes: list[dict], produto_categoria_map: dict) -> pd.Series:
    """Recebe uma lista de recomendações (com produto_id) e retorna a
    distribuição percentual por categoria."""
    categorias = [produto_categoria_map.get(r["produto_id"]) for r in recomendacoes]
    contagem = pd.Series(categorias).value_counts(normalize=True)
    return contagem


def classificar_psi(psi: float) -> str:
    if psi < 0.1:
        return "sem drift relevante"
    elif psi < 0.25:
        return "drift moderado - monitorar"
    else:
        return "drift significativo - considerar retreinar"


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.data_loader import load_transacoes

    df = load_transacoes()
    df["data_compra"] = pd.to_datetime(df["data_compra"])
    df = df.sort_values("data_compra")

    # Split simples: primeira metade do histórico = baseline, segunda = atual
    corte = df["data_compra"].quantile(0.5)
    baseline = df[df["data_compra"] < corte]
    atual = df[df["data_compra"] >= corte]

    dist_baseline = baseline["categoria"].value_counts(normalize=True)
    dist_atual = atual["categoria"].value_counts(normalize=True)

    print(f"Período baseline: até {corte.date()} ({len(baseline)} transações)")
    print(f"Período atual:    a partir de {corte.date()} ({len(atual)} transações)")

    print("\nDistribuição por categoria (baseline):")
    print(dist_baseline)
    print("\nDistribuição por categoria (atual):")
    print(dist_atual)

    psi = calcular_psi(dist_baseline, dist_atual)
    print(f"\nPSI = {psi:.4f} -> {classificar_psi(psi)}")
