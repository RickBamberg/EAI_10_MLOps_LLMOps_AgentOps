"""v3 - Híbrido: Collaborative Filtering (ALS) + Content-based (TF-IDF
sobre nome/categoria do produto) + rerank por combinação ponderada.

Objetivo de estudo: mostrar como combinar sinal comportamental (CF) com
sinal de conteúdo (similaridade textual) -- útil justamente quando o
sinal comportamental é fraco (nosso caso, lift ~1.0), pois o
content-based não depende de padrão de co-compra pra fazer sentido.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from models.v2_collaborative import CollaborativeRecommender


class HybridRecommender:
    def __init__(self, cf_model: CollaborativeRecommender, peso_cf: float = 0.5):
        """
        peso_cf: peso do score do CF na combinação final (0 a 1).
                 peso_content = 1 - peso_cf.
        """
        self.cf_model = cf_model
        self.peso_cf = peso_cf
        self.produto_ids = None
        self.matriz_similaridade = None  # produto x produto (conteúdo)

    def fit_content(self, df_produtos: pd.DataFrame):
        """
        df_produtos precisa ter colunas: produto_id, produto_nome, categoria
        (uma linha por produto distinto).
        """
        df_produtos = df_produtos.drop_duplicates(subset=["produto_id"]).reset_index(drop=True)
        self.produto_ids = df_produtos["produto_id"].tolist()

        texto = (df_produtos["produto_nome"] + " " + df_produtos["categoria"]).fillna("")
        tfidf = TfidfVectorizer(min_df=1, stop_words=None)
        matriz_tfidf = tfidf.fit_transform(texto)
        self.matriz_similaridade = cosine_similarity(matriz_tfidf)
        self._produto_idx = {pid: i for i, pid in enumerate(self.produto_ids)}
        return self

    def _score_conteudo(self, produtos_comprados: list, top_k: int) -> dict:
        """Score de conteúdo: similaridade média com os produtos já comprados pelo cliente."""
        idxs_comprados = [self._produto_idx[p] for p in produtos_comprados if p in self._produto_idx]
        if not idxs_comprados:
            return {}

        sims_medias = self.matriz_similaridade[idxs_comprados].mean(axis=0)
        scores = {self.produto_ids[i]: sims_medias[i] for i in range(len(self.produto_ids))}
        # remove produtos já comprados
        for p in produtos_comprados:
            scores.pop(p, None)
        return scores

    def recomendar(self, cliente_id, produtos_comprados: list, top_k: int = 5):
        """
        produtos_comprados: histórico do cliente (necessário pro content-based,
        que não depende do treino do ALS, só da similaridade de conteúdo).
        """
        # Score do CF (ALS) -- vazio se cliente não estiver no treino (cold-start)
        recs_cf = self.cf_model.recomendar(cliente_id, top_k=len(self.produto_ids))
        scores_cf = {r["produto_id"]: r["score"] for r in recs_cf}
        max_cf = max(scores_cf.values()) if scores_cf else 1.0

        # Score de conteúdo
        scores_content = self._score_conteudo(produtos_comprados, top_k)
        max_content = max(scores_content.values()) if scores_content else 1.0

        # Combina (normalizando cada score pelo próprio máximo, pra ficarem na mesma escala)
        todos_produtos = set(scores_cf) | set(scores_content)
        combinados = []
        for pid in todos_produtos:
            s_cf = scores_cf.get(pid, 0) / max_cf if max_cf else 0
            s_content = scores_content.get(pid, 0) / max_content if max_content else 0
            score_final = self.peso_cf * s_cf + (1 - self.peso_cf) * s_content
            combinados.append((pid, score_final))

        combinados.sort(key=lambda x: x[1], reverse=True)
        return [{"produto_id": pid, "score": float(score)} for pid, score in combinados[:top_k]]
