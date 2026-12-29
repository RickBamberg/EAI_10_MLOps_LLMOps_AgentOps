"""v1 - Baseline: recomendação por popularidade / regras.

Serve como fallback para cold-start (cliente novo, sem histórico)
e como referência mínima de qualidade para comparar v2/v3 no MLflow.
"""
import pandas as pd


def top_produtos_globais(df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    return (
        df.groupby(["produto_id", "produto_nome"])["valor"]
        .sum()
        .reset_index()
        .sort_values("valor", ascending=False)
        .head(top_k)
    )


def top_produtos_por_categoria(df: pd.DataFrame, categoria: str, top_k: int = 5) -> pd.DataFrame:
    sub = df[df["categoria"] == categoria]
    return top_produtos_globais(sub, top_k)
