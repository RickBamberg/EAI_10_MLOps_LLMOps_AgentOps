"""Avalia v1 (popularidade) e v2 (ALS) com split temporal e loga no MLflow.

Split: para cada cliente, a última compra (por data) vai pro teste,
o resto vai pro treino -- avalia se o modelo recomenda produtos que o
cliente realmente comprou depois.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import mlflow
import pandas as pd
from core.data_loader import load_transacoes
from models.v1_popularity import top_produtos_globais
from models.v2_collaborative import CollaborativeRecommender

mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'data' / 'mlflow.db').as_posix()}")
mlflow.set_experiment("Recomendacao_MLOps")

def split_treino_teste(df: pd.DataFrame):
    df = df.sort_values("data_compra")
    ultima_compra = df.groupby("cliente_id").tail(1)
    treino = df.drop(ultima_compra.index)
    teste = ultima_compra
    return treino, teste


def precision_recall_at_k(recomendados: set, relevante: set, k: int):
    if not recomendados:
        return 0.0, 0.0
    acertos = len(recomendados & relevante)
    precision = acertos / k
    recall = acertos / len(relevante) if relevante else 0.0
    return precision, recall


def avaliar_v1(treino: pd.DataFrame, teste: pd.DataFrame, k: int = 5):
    top = top_produtos_globais(treino, top_k=k)
    recomendados = set(top["produto_id"])
    precisions, recalls = [], []
    for cliente_id, grupo in teste.groupby("cliente_id"):
        relevante = set(grupo["produto_id"])
        p, r = precision_recall_at_k(recomendados, relevante, k)
        precisions.append(p)
        recalls.append(r)
    coverage = len(recomendados) / treino["produto_id"].nunique()
    return {
        "precision_at_k": sum(precisions) / len(precisions),
        "recall_at_k": sum(recalls) / len(recalls),
        "coverage": coverage,
    }


def avaliar_v2(treino: pd.DataFrame, teste: pd.DataFrame, k: int = 5):
    model = CollaborativeRecommender(alpha=40.0)
    model.fit(treino)

    precisions, recalls = [], []
    produtos_recomendados_geral = set()
    for cliente_id, grupo in teste.groupby("cliente_id"):
        relevante = set(grupo["produto_id"])
        recs = model.recomendar(cliente_id, top_k=k)
        recomendados = {r["produto_id"] for r in recs}
        produtos_recomendados_geral |= recomendados
        p, r = precision_recall_at_k(recomendados, relevante, k)
        precisions.append(p)
        recalls.append(r)

    coverage = len(produtos_recomendados_geral) / treino["produto_id"].nunique()
    return {
        "precision_at_k": sum(precisions) / len(precisions),
        "recall_at_k": sum(recalls) / len(recalls),
        "coverage": coverage,
    }


def logar_no_mlflow(nome_versao: str, metricas: dict):
    with mlflow.start_run(run_name=nome_versao):
        mlflow.log_param("versao", nome_versao)
        for nome_metrica, valor in metricas.items():
            mlflow.log_metric(nome_metrica, valor)


if __name__ == "__main__":
    df = load_transacoes()
    treino, teste = split_treino_teste(df)

    print(f"Treino: {len(treino)} transações | Teste: {len(teste)} transações (1 por cliente)")

    print("\nAvaliando v1 (popularidade)...")
    metricas_v1 = avaliar_v1(treino, teste, k=5)
    print(metricas_v1)
    logar_no_mlflow("v1_popularidade", metricas_v1)

    print("\nAvaliando v2 (ALS)...")
    metricas_v2 = avaliar_v2(treino, teste, k=5)
    print(metricas_v2)
    logar_no_mlflow("v2_als", metricas_v2)

    print("\nRode 'mlflow ui' na raiz do projeto para comparar visualmente.")
