"""Carrega dados do banco relacional já usado pelo agente de vendas
(projeto 1 - DBVendas.db) para uso no recomendador.

Junta vendas + itens_vendas + produtos (+ subcategorias/categorias) para
obter o histórico cliente-produto com as colunas mínimas necessárias:
cliente_id, produto_id, produto_nome, categoria, data_compra, valor
"""
import pandas as pd
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # raiz do 03 (pai de core/)
DB_PATH = PROJECT_ROOT / "data" / "DBVendas.db"

_QUERY_TRANSACOES = """
SELECT
    v.id_cliente        AS cliente_id,
    iv.id_produto        AS produto_id,
    p.descricao_produto  AS produto_nome,
    cat.categoria         AS categoria,
    v.data_venda          AS data_compra,
    iv.qtde * iv.valor_unitario AS valor
FROM vendas v
JOIN itens_vendas iv   ON v.id_pedido = iv.id_pedido
JOIN produtos p        ON iv.id_produto = p.id_produto
JOIN subcategorias sc  ON p.id_subcategoria = sc.id_subcategoria
JOIN categorias cat    ON sc.id_categoria = cat.id_categoria
"""


def load_transacoes(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Retorna o histórico cliente-produto usado para treinar os modelos."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(_QUERY_TRANSACOES, conn)
    return df


def build_matriz_cliente_produto(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot cliente x produto com contagem/valor de compras (input do CF)."""
    return df.pivot_table(
        index="cliente_id",
        columns="produto_id",
        values="valor",
        aggfunc="sum",
        fill_value=0,
    )
