# Execução (da raiz do projeto):
#     streamlit run monitoring/dashboard/dashboard_app.py
#
# Lê os relatórios gerados por `python -m monitoring.monitor --model v2|v3`:
#     v3 -> monitoring/reports/drift_report_*.json
#     v2 -> monitoring/reports/v2/drift_report_*.json
# e o baseline de cada versão em monitoring/baseline/baseline_<versão>.json.

import glob
import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Monitoramento do Modelo de Fraude", layout="wide")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPORT_DIR_BASE = os.path.join(BASE_DIR, "monitoring", "reports")
BASELINE_DIR = os.path.join(BASE_DIR, "monitoring", "baseline")

# Pasta de relatórios de cada versão (a v2 fica em subpasta, igual ao monitor.py)
MODELOS = {
    "v3": REPORT_DIR_BASE,
    "v2": os.path.join(REPORT_DIR_BASE, "v2"),
}

# Mesmos limites do monitor.py
PSI_ATENCAO = 0.10
PSI_CRITICO = 0.25
MIN_RECOMENDADO = 1000  # abaixo disso PSI/KS ficam instáveis

# Camada LLM (src/llm): a v3 enfileira transações com prob >= LLM_GATILHO e o worker grava os insights
LOG_DIR = os.path.join(BASE_DIR, "monitoring", "logs")
INSIGHTS_PATH = os.path.join(LOG_DIR, "llm_insights.json")
QUEUE_PATH = os.path.join(LOG_DIR, "llm_queue.json")
LLM_GATILHO = 0.6

# Log de predições (todas as versões) e amostras de referência do treino
LOG_PATH = os.path.join(LOG_DIR, "prediction_log.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
CUSTO_POR_1K_TOKENS = 0.00014  # mesma fórmula do dashboard antigo (preço de entrada, aproximado)


# ============================================================
# CARGA
# ============================================================

@st.cache_data
def ler_json(path, mtime):
    """mtime entra só para invalidar o cache quando o arquivo muda."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def carregar_relatorios(versao):
    """Relatórios da versão, em ordem cronológica. Glob sem recursão: a pasta da v3
    contém a subpasta v2. Relatórios sem model_version (cadeia antiga) são ignorados."""
    pasta = MODELOS[versao]
    relatorios, ignorados = [], 0
    for caminho in glob.glob(os.path.join(pasta, "drift_report_*.json")):
        try:
            dados = ler_json(caminho, os.path.getmtime(caminho))
        except (OSError, json.JSONDecodeError):
            ignorados += 1
            continue
        if dados.get("model_version") != versao or "data_drift" not in dados:
            ignorados += 1
            continue
        relatorios.append({"nome": os.path.basename(caminho), "dados": dados})
    relatorios.sort(key=lambda r: r["dados"].get("timestamp", ""))
    return relatorios, ignorados


def carregar_baseline(versao):
    caminho = os.path.join(BASELINE_DIR, f"baseline_{versao}.json")
    if not os.path.exists(caminho):
        return None
    return ler_json(caminho, os.path.getmtime(caminho))


@st.cache_data
def ler_csv(path, mtime):
    return pd.read_csv(path, low_memory=False)


def carregar_referencia(versao):
    """Amostra de referência do treino (a mesma que o monitor usa para PSI/KS)."""
    caminho = os.path.join(ARTIFACTS_DIR, f"model_{versao}", f"reference_features_{versao}.csv")
    if not os.path.exists(caminho):
        return None
    return ler_csv(caminho, os.path.getmtime(caminho))


def carregar_log_versao(versao):
    """Predições da versão no log atual (o log arquivado fica de fora)."""
    if not os.path.exists(LOG_PATH):
        return None
    df = ler_csv(LOG_PATH, os.path.getmtime(LOG_PATH))
    if "model_version" not in df.columns:
        return None
    return df[df["model_version"] == versao]


def carregar_lista(caminho):
    """Lista JSON (insights ou fila). Devolve (dados, erro); erro=True quando o arquivo existe
    mas não pôde ser lido (ex.: o worker estava gravando naquele instante)."""
    if not os.path.exists(caminho):
        return [], False
    try:
        dados = ler_json(caminho, os.path.getmtime(caminho))
    except (OSError, json.JSONDecodeError):
        return [], True
    return (dados if isinstance(dados, list) else []), False


@st.cache_data
def _mapa_request_versao(assinatura):
    mapa = {}
    for caminho, _ in assinatura:
        try:
            df = pd.read_csv(caminho, usecols=lambda c: c in ("request_id", "model_version"),
                             low_memory=False)
        except (OSError, ValueError, pd.errors.ParserError):
            continue
        if {"request_id", "model_version"} <= set(df.columns):
            mapa.update(zip(df["request_id"].astype(str), df["model_version"].astype(str)))
    return mapa


def mapa_request_versao():
    """request_id -> model_version, lendo o log atual e os arquivados (o gerar_trafego
    arquiva o log a cada lote). Os arquivos de insights e da fila não têm a versão."""
    caminhos = sorted(glob.glob(os.path.join(LOG_DIR, "prediction_log*.csv")))
    return _mapa_request_versao(tuple((c, os.path.getmtime(c)) for c in caminhos))


# ============================================================
# AUXILIARES
# ============================================================

def fmt(v, casas=4):
    return "—" if v is None else f"{v:.{casas}f}"


def delta_pct(base, prod):
    """Variação com sinal (o relatório só guarda o valor absoluto)."""
    if base is None or prod is None or abs(base) < 1e-12:
        return None
    return (prod - base) / abs(base) * 100


def status_psi(psi):
    if psi is None:
        return "OK"
    if psi > PSI_CRITICO:
        return "Crítico"
    if psi > PSI_ATENCAO:
        return "Atenção"
    return "OK"


def rotulo_relatorio(r):
    d = r["dados"]
    ts = str(d.get("timestamp", ""))[:19].replace("T", " ")
    return f"{ts} · janela {d.get('window_days', '?')}d"


def montar_historico(relatorios):
    linhas = []
    for r in relatorios:
        d = r["dados"]
        feats = d.get("data_drift", {}).get("features", {})
        psis = [v.get("psi") for v in feats.values() if v.get("psi") is not None]
        pred = d.get("prediction_drift", {})
        perf = d.get("operational_performance", {})
        lat = perf.get("latency", {})
        resumo = d.get("summary", {})
        linhas.append({
            "timestamp": pd.to_datetime(d.get("timestamp")),
            "alertas_criticos": resumo.get("critical_alerts"),
            "avisos": resumo.get("warnings"),
            "psi_max": max(psis) if psis else None,
            "prob_media": pred.get("mean_proba_production"),
            "taxa_fraude_pred": pred.get("fraud_rate_production"),
            "volume": perf.get("volume", {}).get("total_predictions"),
            "lat_p50": lat.get("p50"),
            "lat_p95": lat.get("p95"),
        })
    return pd.DataFrame(linhas).set_index("timestamp")


def _rotulo_valor(v):
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def comparar_distribuicao(ref, prod):
    """% de linhas por faixa na referência e na produção, com as mesmas faixas.
    Poucos valores distintos: uma faixa por valor. Senão: decis da referência (cada faixa
    tem ~10% da referência, então o desvio da produção mostra para onde a massa andou)."""
    ref, prod = ref.dropna(), prod.dropna()
    if ref.nunique() <= 15:
        valores = sorted(set(ref.unique()) | set(prod.unique()))
        ordem = [_rotulo_valor(v) for v in valores]
        pct_ref = ref.value_counts(normalize=True).reindex(valores, fill_value=0) * 100
        pct_prod = prod.value_counts(normalize=True).reindex(valores, fill_value=0) * 100
    else:
        bordas = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        bordas[0], bordas[-1] = -np.inf, np.inf
        ordem = []
        for i in range(len(bordas) - 1):
            lo, hi = bordas[i], bordas[i + 1]
            if np.isneginf(lo):
                texto = f"≤ {hi:.3g}"
            elif np.isposinf(hi):
                texto = f"> {lo:.3g}"
            else:
                texto = f"{lo:.3g} a {hi:.3g}"
            ordem.append(f"D{i + 1} ({texto})")
        pct_ref = pd.cut(ref, bordas, labels=ordem).value_counts(normalize=True).reindex(ordem, fill_value=0) * 100
        pct_prod = pd.cut(prod, bordas, labels=ordem).value_counts(normalize=True).reindex(ordem, fill_value=0) * 100
    df = pd.DataFrame({
        "faixa": ordem * 2,
        "fonte": ["Referência (treino)"] * len(ordem) + ["Produção"] * len(ordem),
        "pct": list(pct_ref.values) + list(pct_prod.values),
    })
    return df, ordem


def grafico_psi(df):
    cores = alt.Scale(domain=["OK", "Atenção", "Crítico"],
                      range=["#2e9e5b", "#e0a800", "#d64545"])
    barras = alt.Chart(df).mark_bar().encode(
        x=alt.X("psi:Q", title="PSI"),
        y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.Color("status:N", scale=cores, legend=alt.Legend(title="Status")),
        tooltip=["feature", "tipo", alt.Tooltip("psi:Q", format=".3f"), "status"],
    )
    limites = alt.Chart(pd.DataFrame({"psi": [PSI_ATENCAO, PSI_CRITICO]})).mark_rule(
        strokeDash=[4, 4], color="gray"
    ).encode(x="psi:Q")
    return (barras + limites).properties(width="container", height=28 * len(df) + 40)


def grafico_faixas(faixas):
    total = sum(faixas.values()) or 1
    df = pd.DataFrame({
        "faixa": list(faixas.keys()),
        "pct": [v / total * 100 for v in faixas.values()],
    })
    return alt.Chart(df).mark_bar().encode(
        x=alt.X("faixa:N", sort=list(faixas.keys()), title=None, axis=alt.Axis(labelAngle=-20)),
        y=alt.Y("pct:Q", title="% das predições"),
        tooltip=["faixa", alt.Tooltip("pct:Q", format=".1f")],
    ).properties(width="container", height=260)


# ============================================================
# PÁGINA
# ============================================================

with st.sidebar:
    st.header("Filtros")
    versao = st.selectbox("Versão do modelo", list(MODELOS), index=0)
    relatorios, ignorados = carregar_relatorios(versao)

    idx = None
    if relatorios:
        opcoes = list(range(len(relatorios) - 1, -1, -1))  # mais recente primeiro
        idx = st.selectbox("Relatório", opcoes, format_func=lambda i: rotulo_relatorio(relatorios[i]))
        st.caption(f"{len(relatorios)} relatório(s) da {versao}")
    st.button("Recarregar")
    if ignorados:
        st.caption(f"{ignorados} arquivo(s) ignorado(s) (outra versão, esquema antigo ou ilegível).")

st.title(f"📊 Monitoramento do Modelo de Fraude — {versao}")

if not relatorios:
    st.warning(
        f"Nenhum relatório da {versao} em `{os.path.relpath(MODELOS[versao], BASE_DIR)}`. "
        f"Gere um com: `python -m monitoring.monitor --model {versao} --window 1`"
    )
    st.stop()

baseline = carregar_baseline(versao)
d = relatorios[idx]["dados"]
drift = d.get("data_drift", {})
pred = d.get("prediction_drift", {})
perf = d.get("operational_performance", {})
resumo = d.get("summary", {})
volume = perf.get("volume", {}).get("total_predictions")
lat = perf.get("latency", {})

st.caption(f"Relatório de {str(d.get('timestamp', ''))[:19].replace('T', ' ')} · "
           f"janela de {d.get('window_days', '?')} dia(s)")

# ---------- KPIs ----------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Volume", "—" if volume is None else f"{volume:,}".replace(",", "."))

d_prob = delta_pct(pred.get("mean_proba_baseline"), pred.get("mean_proba_production"))
c2.metric("Prob. média", fmt(pred.get("mean_proba_production")),
          delta=None if d_prob is None else f"{d_prob:+.1f}% vs baseline", delta_color="inverse")

d_taxa = delta_pct(pred.get("fraud_rate_baseline"), pred.get("fraud_rate_production"))
c3.metric("Taxa de fraude predita", fmt(pred.get("fraud_rate_production")),
          delta=None if d_taxa is None else f"{d_taxa:+.1f}% vs baseline", delta_color="inverse")

c4.metric("Alertas críticos (PSI)", resumo.get("critical_alerts", "—"))
c4.caption(f"{resumo.get('warnings', 0)} aviso(s)")
c5.metric("Latência P95 (ms)", fmt(lat.get("p95"), 1))

if volume is not None and volume < MIN_RECOMENDADO:
    st.info(f"Só {volume} predições nesta janela. PSI e KS ficam instáveis com poucas "
            f"amostras (recomendado: >{MIN_RECOMENDADO}).")

st.divider()

tab_drift, tab_pred, tab_dist, tab_op, tab_hist, tab_llm = st.tabs(
    ["Data drift", "Predições", "Distribuições", "Operacional", "Histórico", "Insights LLM"]
)

# ---------- DATA DRIFT ----------
with tab_drift:
    feats = drift.get("features", {})
    if not feats:
        st.info("Relatório sem features analisadas.")
    else:
        df_f = pd.DataFrame([{
            "feature": nome,
            "tipo": v.get("tipo"),
            "psi": v.get("psi"),
            "ks": v.get("ks_statistic"),
            "ks_pvalue": v.get("ks_pvalue"),
            "mediana_base": v.get("median_baseline"),
            "mediana_prod": v.get("median_production"),
            "var_mediana_pct": v.get("median_change_pct"),
            "status": status_psi(v.get("psi")),
        } for nome, v in feats.items()]).sort_values("psi", ascending=False)

        st.subheader("PSI por feature")
        st.caption(f"Linhas tracejadas: atenção em {PSI_ATENCAO} e crítico em {PSI_CRITICO}.")
        st.altair_chart(grafico_psi(df_f))

        st.subheader("Detalhe")
        st.dataframe(
            df_f,
            hide_index=True,
            column_config={
                "psi": st.column_config.NumberColumn("PSI", format="%.3f"),
                "ks": st.column_config.NumberColumn("KS", format="%.3f"),
                "ks_pvalue": st.column_config.NumberColumn("KS p-valor", format="%.3g"),
                "mediana_base": st.column_config.NumberColumn("Mediana (treino)", format="%.4g"),
                "mediana_prod": st.column_config.NumberColumn("Mediana (produção)", format="%.4g"),
                "var_mediana_pct": st.column_config.NumberColumn("Δ mediana %", format="%.1f"),
            },
        )

        instaveis = df_f[df_f["feature"].isin(["age", "gender_encoded"]) & (df_f["status"] != "OK")]
        if not instaveis.empty:
            st.caption("ℹ️ `age` e `gender_encoded` são atributos do cliente, não da transação: "
                       "o PSI deles oscila com poucos clientes na janela.")

    if drift.get("ignoradas"):
        st.caption("Ignoradas: " + ", ".join(f"{k} ({v})" for k, v in drift["ignoradas"].items()))

# ---------- PREDIÇÕES ----------
with tab_pred:
    if not pred:
        st.info("Relatório sem dados de predição.")
    else:
        col_a, col_b = st.columns(2)
        col_a.metric("Prob. média — baseline", fmt(pred.get("mean_proba_baseline")))
        col_a.metric("Prob. média — produção", fmt(pred.get("mean_proba_production")),
                     delta=None if d_prob is None else f"{d_prob:+.1f}%", delta_color="inverse")
        col_b.metric("Taxa de fraude — baseline", fmt(pred.get("fraud_rate_baseline")))
        col_b.metric("Taxa de fraude — produção", fmt(pred.get("fraud_rate_production")),
                     delta=None if d_taxa is None else f"{d_taxa:+.1f}%", delta_color="inverse")

        if pred.get("alerta"):
            st.warning(pred["alerta"])

        diag = pred.get("diagnostico")
        if not diag:
            st.info("O diagnóstico detalhado só é gerado quando a prob. média muda mais de 50%.")
        else:
            st.subheader("Diagnóstico do drift")

            if diag.get("distribuicao"):
                st.markdown("**Percentis da probabilidade (produção)**")
                st.bar_chart(pd.Series(diag["distribuicao"]))
                bp = (baseline or {}).get("predictions", {})
                if bp.get("q50") is not None or bp.get("q90") is not None:
                    st.caption(f"Baseline: P50 = {fmt(bp.get('q50'))} · P90 = {fmt(bp.get('q90'))}")

            if diag.get("faixas_risco"):
                st.markdown("**Faixas de risco**")
                st.altair_chart(grafico_faixas(diag["faixas_risco"]))

            if diag.get("features_suspeitas"):
                st.markdown("**Features associadas a probabilidades mais altas**")
                st.dataframe(
                    pd.DataFrame(diag["features_suspeitas"]),
                    hide_index=True,
                    column_config={
                        "diff": st.column_config.NumberColumn("Δ prob.", format="%.4f"),
                        "proba_q4": st.column_config.NumberColumn("Prob. (Q4)", format="%.4f"),
                        "proba_q1_3": st.column_config.NumberColumn("Prob. (Q1-3)", format="%.4f"),
                    },
                )

            if diag.get("tendencia_temporal") is not None:
                st.metric("Tendência temporal (2ª vs 1ª metade)", f"{diag['tendencia_temporal']:+.1f}%")

# ---------- DISTRIBUIÇÕES ----------
with tab_dist:
    log_v = carregar_log_versao(versao)
    if log_v is None or log_v.empty:
        st.info(f"Sem predições da {versao} no log atual (`monitoring/logs/prediction_log.csv`).")
    else:
        st.caption(f"{len(log_v):,} predições da {versao} no log atual.".replace(",", "."))
        if "timestamp" in log_v.columns:
            periodo = pd.to_datetime(log_v["timestamp"], errors="coerce")
            st.caption(f"Período: {periodo.min():%d/%m/%Y %H:%M} a {periodo.max():%d/%m/%Y %H:%M}.")

        if "probability" in log_v.columns:
            st.subheader("Probabilidades de fraude (produção)")
            hist_prob = alt.Chart(log_v[["probability"]]).mark_bar().encode(
                x=alt.X("probability:Q", bin=alt.Bin(step=0.05), title="Probabilidade"),
                y=alt.Y("count()", title="Predições (escala log)", scale=alt.Scale(type="symlog")),
            )
            cortes = alt.Chart(pd.DataFrame({"x": [0.5, LLM_GATILHO]})).mark_rule(
                color="red", strokeDash=[4, 4]
            ).encode(x="x:Q")
            st.altair_chart((hist_prob + cortes).properties(width="container", height=260))
            gatilho_txt = f"{LLM_GATILHO:.1f}".replace(".", ",")
            st.caption(f"Linhas: limiar de alerta (0,5) e gatilho do LLM ({gatilho_txt}). "
                       f"Predições ≥ 0,5: {(log_v['probability'] >= 0.5).sum()} · "
                       f"≥ {gatilho_txt}: {(log_v['probability'] >= LLM_GATILHO).sum()}.")

        st.subheader("Feature: referência do treino vs produção")
        ref = carregar_referencia(versao)
        if ref is None:
            st.info(f"Referência não encontrada em `artifacts/model_{versao}/reference_features_{versao}.csv`.")
        else:
            candidatas = [c for c in ref.columns if c in log_v.columns and ref[c].nunique() > 1]
            feat = st.selectbox("Feature", candidatas)
            df_cmp, ordem = comparar_distribuicao(ref[feat], log_v[feat])
            cores = alt.Scale(domain=["Referência (treino)", "Produção"], range=["#4c78a8", "#e45756"])
            graf = alt.Chart(df_cmp).mark_bar().encode(
                x=alt.X("fonte:N", title=None, axis=None),
                y=alt.Y("pct:Q", title="% das linhas"),
                color=alt.Color("fonte:N", scale=cores, legend=alt.Legend(title=None)),
                column=alt.Column("faixa:N", sort=ordem, title=None,
                                  header=alt.Header(labelAngle=-45, labelAlign="right")),
                tooltip=["faixa", "fonte", alt.Tooltip("pct:Q", format=".1f")],
            ).properties(width=26, height=220)
            st.altair_chart(graf)
            st.caption("Para features contínuas, as faixas são os decis da referência (cada uma tem ~10% "
                       "do treino). Barras vermelhas muito diferentes das azuis indicam drift.")

# ---------- OPERACIONAL ----------
with tab_op:
    if lat:
        o1, o2, o3, o4, o5 = st.columns(5)
        o1.metric("Média (ms)", fmt(lat.get("mean"), 1))
        o2.metric("Mediana (ms)", fmt(lat.get("p50"), 1))
        o3.metric("P95 (ms)", fmt(lat.get("p95"), 1))
        o4.metric("P99 (ms)", fmt(lat.get("p99"), 1))
        o5.metric("Máx (ms)", fmt(lat.get("max"), 1))
        if lat.get("p95") is not None and lat["p95"] > 1000:
            st.error("P95 de latência acima de 1 s.")
        elif lat.get("p50") is not None and lat["p50"] > 500:
            st.warning("Mediana de latência acima de 500 ms.")
        if lat.get("max") is not None and lat["max"] > 10000:
            st.caption(f"Há requisição isolada de {lat['max'] / 1000:.1f} s (outlier; conferir o log).")
    else:
        st.info("Relatório sem dados de latência.")

    vol = perf.get("volume", {})
    if vol:
        por_dia = vol.get("predictions_per_day")
        st.metric("Predições por dia (média da janela)",
                  "—" if por_dia is None else f"{por_dia:,.0f}".replace(",", "."))

# ---------- HISTÓRICO ----------
with tab_hist:
    hist = montar_historico(relatorios)
    if len(hist) < 2:
        st.info("São necessários ao menos 2 relatórios para mostrar a evolução.")
    else:
        st.caption("Cada ponto é um relatório; janelas e volumes podem diferir entre execuções.")
        st.subheader("PSI máximo")
        st.line_chart(hist["psi_max"])
        st.subheader("Alertas críticos e avisos")
        st.line_chart(hist[["alertas_criticos", "avisos"]])
        st.subheader("Probabilidade média")
        st.line_chart(hist["prob_media"])
        st.subheader("Taxa de fraude predita")
        st.line_chart(hist["taxa_fraude_pred"])
        st.subheader("Latência (ms)")
        st.line_chart(hist[["lat_p50", "lat_p95"]])
        st.subheader("Volume")
        st.line_chart(hist["volume"])

# ---------- INSIGHTS LLM ----------
with tab_llm:
    insights, erro_ins = carregar_lista(INSIGHTS_PATH)
    fila, erro_fila = carregar_lista(QUEUE_PATH)
    if erro_ins or erro_fila:
        st.warning("Arquivo do LLM ilegível neste instante (o worker pode estar gravando). "
                   "Clique em Recarregar.")

    mapa = mapa_request_versao()
    incluir_sem_log = st.checkbox(
        "Incluir itens sem correspondência no log (ex.: testes antigos)", value=False)

    def da_versao(item):
        v = mapa.get(str(item.get("request_id")))
        return v == versao or (v is None and incluir_sem_log)

    ins = [i for i in insights if da_versao(i)]
    ids_prontos = {str(i.get("request_id")) for i in insights}
    # O campo "processed" da fila nunca é atualizado pelo worker: o que vale é existir insight
    pend = [q for q in fila if da_versao(q) and str(q.get("request_id")) not in ids_prontos]
    falhas = [i for i in ins if not i.get("success", True)]
    tokens = sum(i.get("tokens_used", 0) or 0 for i in ins)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Insights", len(ins))
    m2.metric("Falhas", len(falhas))
    m3.metric("Na fila", len(pend))
    m4.metric("Tokens", f"{tokens:,}".replace(",", "."))
    m5.metric("Custo estimado (US$)", f"{tokens * CUSTO_POR_1K_TOKENS / 1000:.4f}")
    st.caption(f"O LLM é acionado para prob. ≥ {LLM_GATILHO}. Os arquivos de insights e da fila não "
               f"guardam a versão do modelo: a ligação com a {versao} é feita pelo request_id no log "
               f"de predições (atual e arquivados).")

    if not ins and not pend:
        st.info(f"Nenhum item do LLM ligado à {versao} no log. "
                f"Pelo desenho do projeto, só a v3 aciona o LLM.")
    if pend:
        st.warning(f"{len(pend)} item(ns) aguardando o worker (`python src/llm/llm_worker.py`).")

    if ins:
        ordenados = sorted(ins, key=lambda x: x.get("generated_at", ""), reverse=True)

        st.subheader("Mais recentes")
        for k, i in enumerate(ordenados[:5]):
            t = i.get("transaction") or {}
            quando = str(i.get("generated_at", ""))[:19].replace("T", " ")
            rotulo = (f"{quando} · prob {(i.get('fraud_probability') or 0):.1%} · "
                      f"{t.get('category', 'N/A')} · R$ {(t.get('amount') or 0):,.2f}")
            with st.expander(rotulo, expanded=(k == 0)):
                # "R$ ... R$ ..." num mesmo texto vira fórmula LaTeX no markdown: escapar o $
                texto = str(i.get("insight", "")).replace("$", r"\$")
                if i.get("success", True):
                    st.markdown(texto)
                else:
                    st.error(texto or "Falha sem detalhe")
                st.caption(f"request_id {i.get('request_id')} · {i.get('llm_used', '?')} · "
                           f"{i.get('tokens_used', 0)} tokens")
                if i.get("model_features"):
                    st.caption("Sinais enviados ao LLM: " + " · ".join(
                        f"{k}={v:.3g}" if isinstance(v, (int, float)) else f"{k}={v}"
                        for k, v in i["model_features"].items()))

        st.subheader("Todos os insights")
        df_ins = pd.DataFrame([{
            "gerado_em": pd.to_datetime(i.get("generated_at"), errors="coerce"),
            "prob": i.get("fraud_probability"),
            "categoria": (i.get("transaction") or {}).get("category"),
            "valor": (i.get("transaction") or {}).get("amount"),
            "cliente": (i.get("transaction") or {}).get("customer"),
            "ok": bool(i.get("success", True)),
            "tokens": i.get("tokens_used"),
            "request_id": i.get("request_id"),
        } for i in ordenados])
        st.dataframe(
            df_ins,
            hide_index=True,
            column_config={
                "gerado_em": st.column_config.DatetimeColumn("Gerado em", format="DD/MM/YYYY HH:mm"),
                "prob": st.column_config.NumberColumn("Prob.", format="%.3f"),
                "valor": st.column_config.NumberColumn("Valor", format="R$ %.2f"),
            },
        )

    if pend:
        with st.expander(f"Itens na fila ({len(pend)})"):
            st.dataframe(
                pd.DataFrame([{
                    "enfileirado_em": q.get("timestamp"),
                    "prob": q.get("fraud_probability"),
                    "valor": (q.get("transaction") or {}).get("amount"),
                    "cliente": (q.get("transaction") or {}).get("customer"),
                    "request_id": q.get("request_id"),
                } for q in pend]),
                hide_index=True,
            )
