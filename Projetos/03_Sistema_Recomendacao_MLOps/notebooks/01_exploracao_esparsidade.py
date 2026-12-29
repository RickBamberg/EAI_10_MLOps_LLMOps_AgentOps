"""
Exploração da esparsidade da base cliente-produto (DBVendas.db)
Objetivo: decidir entre ALS (implicit) e SVD (surprise) para o v2.

Rodar como script ou copiar células pra um notebook Jupyter.
"""
import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "DBVendas.db"

QUERY = """
SELECT
    v.id_cliente        AS cliente_id,
    iv.id_produto        AS produto_id,
    iv.qtde,
    iv.valor_unitario,
    v.data_venda
FROM vendas v
JOIN itens_vendas iv ON v.id_pedido = iv.id_pedido
"""

with sqlite3.connect(DB_PATH) as conn:
    df = pd.read_sql_query(QUERY, conn)

# --- Estatísticas básicas ---
n_clientes = df["cliente_id"].nunique()
n_produtos = df["produto_id"].nunique()
n_transacoes = len(df)

print(f"Clientes únicos:   {n_clientes}")
print(f"Produtos únicos:   {n_produtos}")
print(f"Transações (linhas de item_venda): {n_transacoes}")

# --- Esparsidade da matriz cliente x produto ---
matriz_possivel = n_clientes * n_produtos
pares_existentes = df.drop_duplicates(subset=["cliente_id", "produto_id"]).shape[0]
esparsidade = 1 - (pares_existentes / matriz_possivel)

print(f"\nCélulas possíveis na matriz (clientes x produtos): {matriz_possivel:,}")
print(f"Pares cliente-produto observados (distintos):        {pares_existentes:,}")
print(f"Esparsidade da matriz:                                {esparsidade:.4%}")

# --- Distribuição de compras por cliente ---
compras_por_cliente = df.groupby("cliente_id")["produto_id"].nunique()
print("\nProdutos distintos comprados por cliente:")
print(compras_por_cliente.describe())

# --- Distribuição de compras por produto ---
compras_por_produto = df.groupby("produto_id")["cliente_id"].nunique()
print("\nClientes distintos por produto:")
print(compras_por_produto.describe())

# --- Regra de decisão simples ---
print("\n--- Recomendação ---")
if esparsidade > 0.98:
    print("Matriz muito esparsa e dados são implícitos (compra/qtde, não nota) -> ALS (implicit) é a escolha mais adequada.")
else:
    print("Matriz relativamente densa -> SVD (surprise) também é viável, mas ALS ainda é razoável por ser dado implícito.")
