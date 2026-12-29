"""Dashboard Streamlit: consulta recomendações, compara v1/v2/v3,
mostra métricas do MLflow e permite exportar resultado para Excel.

Rodar com: streamlit run dashboard/app.py
(as APIs v1/v2/v3 precisam estar rodando em portas separadas, ou
importar os módulos diretamente -- aqui optei por importar direto,
pra não depender de 3 processos uvicorn rodando ao mesmo tempo)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io
import streamlit as st
import pandas as pd

from core.data_loader import load_transacoes
from models.v1_popularity import top_produtos_globais
from models.v2_collaborative import CollaborativeRecommender
from models.v3_hybrid import HybridRecommender
from llm.deepseek_client import DeepSeekClient
from llm.explainer import anexar_explicacoes

st.set_page_config(page_title="Sistema de Recomendação", layout="wide")
st.title("Sistema de Recomendação — Dashboard")


@st.cache_resource
def carregar_modelos():
    df = load_transacoes()
    cf_model = CollaborativeRecommender(alpha=40.0)
    cf_model.fit(df)
    hybrid = HybridRecommender(cf_model=cf_model, peso_cf=0.5)
    hybrid.fit_content(df[["produto_id", "produto_nome", "categoria"]])
    return df, cf_model, hybrid


df, cf_model, hybrid = carregar_modelos()
llm_client = DeepSeekClient()

st.sidebar.header("Consulta")
cliente_id = st.sidebar.number_input("ID do Cliente", min_value=1, value=5000, step=1)
top_k = st.sidebar.slider("Top K", 1, 10, 5)
peso_cf = st.sidebar.slider("peso_cf (v3)", 0.0, 1.0, 0.5, 0.1)
versao = st.sidebar.selectbox("Versão", ["v1 - Popularidade", "v2 - ALS", "v3 - Híbrido + LLM"])
gerar_explicacao = st.sidebar.checkbox("Gerar explicação via LLM (v3)", value=False)
buscar = st.sidebar.button("Buscar recomendações")

historico_cliente = df[df["cliente_id"] == cliente_id]

st.subheader(f"Histórico do cliente {cliente_id}")
st.dataframe(historico_cliente[["produto_id", "produto_nome", "categoria", "valor", "data_compra"]])

if buscar:
    resultado = None

    if versao.startswith("v1"):
        top = top_produtos_globais(df, top_k)
        resultado = top.rename(columns={"valor": "score"})

    elif versao.startswith("v2"):
        recs = cf_model.recomendar(cliente_id, top_k)
        if recs:
            resultado = pd.DataFrame(recs)
            resultado["produto_nome"] = resultado["produto_id"].map(
                df.drop_duplicates("produto_id").set_index("produto_id")["produto_nome"]
            )
        else:
            st.warning("Cliente sem histórico suficiente para o ALS (cold-start). Mostrando popularidade.")
            resultado = top_produtos_globais(df, top_k).rename(columns={"valor": "score"})

    else:  # v3
        hybrid.peso_cf = peso_cf
        produtos_comprados = historico_cliente["produto_id"].tolist()
        if produtos_comprados:
            recs = hybrid.recomendar(cliente_id, produtos_comprados, top_k)
            resultado = pd.DataFrame(recs)
            resultado["produto_nome"] = resultado["produto_id"].map(
                df.drop_duplicates("produto_id").set_index("produto_id")["produto_nome"]
            )
            if gerar_explicacao:
                itens = resultado.to_dict("records")
                cliente_contexto = {"produtos_comprados_nomes": historico_cliente["produto_nome"].unique().tolist()}
                itens = anexar_explicacoes(itens, cliente_contexto, llm_client)
                resultado = pd.DataFrame(itens)
        else:
            st.warning("Cliente sem histórico. Mostrando popularidade (fallback cold-start).")
            resultado = top_produtos_globais(df, top_k).rename(columns={"valor": "score"})

    st.subheader(f"Recomendações ({versao})")
    st.dataframe(resultado)

    # Export para Excel
    buffer = io.BytesIO()
    resultado.to_excel(buffer, index=False, engine="openpyxl")
    st.download_button(
        "Exportar para Excel",
        data=buffer.getvalue(),
        file_name=f"recomendacoes_cliente_{cliente_id}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

st.divider()
st.subheader("Métricas do MLflow (última avaliação)")
st.caption("Rode `python mlflow_tracking/train.py` e depois `mlflow ui` pra ver o comparativo completo v1 vs v2.")
