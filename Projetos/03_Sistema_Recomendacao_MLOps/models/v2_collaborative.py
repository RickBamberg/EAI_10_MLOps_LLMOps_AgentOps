"""v2 - Collaborative Filtering com ALS (implicit).

Dados implícitos: usamos `valor` (qtde * valor_unitario) por par
cliente-produto como peso de confiança -- quanto mais o cliente gastou
naquele produto, mais forte o sinal de preferência, seguindo a
abordagem de "confidence weighting" do paper original do ALS
(Hu, Koren, Volinsky - 2008).
"""
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares


class CollaborativeRecommender:
    def __init__(self, alpha: float = 40.0, factors: int = 50, regularization: float = 0.01, iterations: int = 20):
        """
        alpha: multiplicador de confiança (confidence = 1 + alpha * valor_normalizado).
               Valor padrão (40) é o sugerido no paper original do ALS; pode
               precisar de ajuste fino via validação (precision@k).
        """
        self.alpha = alpha
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42,
        )
        self.cliente_id_to_idx = {}
        self.idx_to_cliente_id = {}
        self.produto_id_to_idx = {}
        self.idx_to_produto_id = {}
        self.matriz_conf = None  # matriz esparsa cliente x produto (confiança)

    def fit(self, df_transacoes: pd.DataFrame):
        """
        df_transacoes precisa ter as colunas: cliente_id, produto_id, valor
        (mesma saída de core.data_loader.load_transacoes(), já agregada
        por par cliente-produto).
        """
        # Agrega valor total por par cliente-produto (caso existam múltiplas compras)
        agregado = (
            df_transacoes.groupby(["cliente_id", "produto_id"])["valor"]
            .sum()
            .reset_index()
        )

        # Mapeia IDs reais -> índices contínuos (exigido pela matriz esparsa)
        clientes_unicos = agregado["cliente_id"].unique()
        produtos_unicos = agregado["produto_id"].unique()

        self.cliente_id_to_idx = {cid: i for i, cid in enumerate(clientes_unicos)}
        self.idx_to_cliente_id = {i: cid for cid, i in self.cliente_id_to_idx.items()}
        self.produto_id_to_idx = {pid: i for i, pid in enumerate(produtos_unicos)}
        self.idx_to_produto_id = {i: pid for pid, i in self.produto_id_to_idx.items()}

        linhas = agregado["cliente_id"].map(self.cliente_id_to_idx)
        colunas = agregado["produto_id"].map(self.produto_id_to_idx)

        # Normaliza valor (0-1) antes de aplicar o multiplicador de confiança,
        # pra alpha ter um efeito consistente independente da escala de preço
        valor_norm = agregado["valor"] / agregado["valor"].max()
        confianca = 1 + self.alpha * valor_norm

        self.matriz_conf = csr_matrix(
            (confianca, (linhas, colunas)),
            shape=(len(clientes_unicos), len(produtos_unicos)),
        )

        self.model.fit(self.matriz_conf)
        return self

    def recomendar(self, cliente_id, top_k: int = 5):
        """Retorna lista de dicts {produto_id, score} para o cliente.
        Se o cliente não existir no histórico (cold-start), retorna lista vazia
        -- nesse caso o chamador deve cair para o v1 (popularidade) como fallback.
        """
        idx_cliente = self.cliente_id_to_idx.get(cliente_id)
        if idx_cliente is None:
            return []

        produto_idxs, scores = self.model.recommend(
            idx_cliente,
            self.matriz_conf[idx_cliente],
            N=top_k,
            filter_already_liked_items=True,  # não recomenda o que já comprou
        )

        return [
            {"produto_id": self.idx_to_produto_id[idx], "score": float(score)}
            for idx, score in zip(produto_idxs, scores)
        ]
