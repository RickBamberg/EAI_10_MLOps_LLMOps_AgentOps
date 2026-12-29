"""
Diagnóstico do v2 (ALS): investigar por que o cliente 5000 recebeu
recomendações que não parecem óbvias dado seu histórico.

Rodar depois de treinar o modelo (usa a mesma lógica do api/v2/main.py).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.data_loader import load_transacoes
from models.v2_collaborative import CollaborativeRecommender

df = load_transacoes()
model = CollaborativeRecommender(alpha=40.0)
model.fit(df)

produto_nome_by_id = (
    df.drop_duplicates(subset=["produto_id"]).set_index("produto_id")["produto_nome"].to_dict()
)

# 1) O que o cliente 5000 realmente comprou
print("=== Histórico do cliente 5000 ===")
hist = df[df["cliente_id"] == 5000]
print(hist[["produto_id", "produto_nome", "valor"]])

# 2) Produtos "parecidos" com a Smart TV (1056), do ponto de vista do modelo
print("\n=== Itens mais parecidos com a Smart TV (produto 1056), segundo o ALS ===")
idx_tv = model.produto_id_to_idx.get(1056)
if idx_tv is not None:
    similares, scores = model.model.similar_items(idx_tv, N=6)
    for idx, score in zip(similares, scores):
        pid = model.idx_to_produto_id[idx]
        print(f"{pid} - {produto_nome_by_id.get(pid)} (score={score:.3f})")

# 3) Quantos clientes compraram tanto a Smart TV quanto o Notebook recomendado (1072)?
compradores_tv = set(df[df["produto_id"] == 1056]["cliente_id"])
compradores_notebook = set(df[df["produto_id"] == 1072]["cliente_id"])
interseccao = compradores_tv & compradores_notebook
print(f"\nClientes que compraram TV (1056): {len(compradores_tv)}")
print(f"Clientes que compraram Notebook (1072): {len(compradores_notebook)}")
print(f"Compraram os dois: {len(interseccao)}")
