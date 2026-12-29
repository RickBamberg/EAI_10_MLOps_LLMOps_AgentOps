"""
Gerador de dashboard HTML (estático) para relatórios de drift - modelos v2 e v3
Execução (da raiz do projeto):
    python -m monitoring.dashboard.generate_dashboard --model v3     (padrão: v3)
    python -m monitoring.dashboard.generate_dashboard --model v2

Usa o relatório mais recente da versão (monitoring/reports/ para a v3, monitoring/reports/v2/
para a v2) e grava dashboard_<versão>.html na mesma pasta do relatório.
"""

import argparse
import html as _html
import json
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
REPORT_DIR_BASE = BASE_DIR / "monitoring" / "reports"

# Mesma organização do monitor.py: a v2 grava em subpasta
MODELOS = {
    "v3": REPORT_DIR_BASE,
    "v2": REPORT_DIR_BASE / "v2",
}

# Limites do monitor.py
PSI_ATENCAO = 0.10
PSI_CRITICO = 0.25
PRED_ATENCAO = 20   # % de variação da prob. média
PRED_CRITICO = 50
MIN_RECOMENDADO = 1000

# Atributos do cliente (não da transação): o PSI oscila quando há poucos clientes na janela
ATRIBUTOS_CLIENTE = {"age", "gender_encoded"}

CSS = """
* { margin: 0; padding: 0; box-sizing: border-box; }
body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 20px;
    min-height: 100vh;
}
.container { max-width: 1400px; margin: 0 auto; }
.header {
    background: white; padding: 30px; border-radius: 15px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2); margin-bottom: 20px;
    display: flex; justify-content: space-between; align-items: center;
}
.header h1 { font-size: 2em; color: #333; }
.version {
    display: inline-block; background: #667eea; color: white; border-radius: 8px;
    padding: 2px 10px; font-size: 0.5em; vertical-align: middle; margin-left: 8px;
}
.status-badge {
    padding: 15px 30px; border-radius: 50px; font-size: 1.5em; font-weight: bold;
}
.grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 20px; margin-bottom: 20px;
}
.card {
    background: white; padding: 25px; border-radius: 15px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2); margin-bottom: 20px;
}
.grid .card { margin-bottom: 0; }
.card h2 {
    color: #333; margin-bottom: 15px; font-size: 1.3em;
    border-bottom: 3px solid #667eea; padding-bottom: 10px;
}
.metric {
    display: flex; justify-content: space-between; align-items: center;
    padding: 15px; margin: 10px 0; background: #f8f9fa; border-radius: 10px;
    border-left: 5px solid #667eea;
}
.metric-label { font-weight: 500; color: #666; }
.metric-value { font-size: 1.5em; font-weight: bold; color: #333; }
.feature-table { width: 100%; border-collapse: collapse; margin-top: 15px; }
.feature-table th {
    background: #667eea; color: white; padding: 12px; text-align: left; font-weight: 600;
}
.feature-table td { padding: 12px; border-bottom: 1px solid #eee; }
.feature-table tr:hover { background: #f8f9fa; }
.alert-box {
    background: #fff3cd; border-left: 5px solid #fd7e14;
    padding: 15px; border-radius: 10px; margin: 15px 0;
}
.danger-box {
    background: #f8d7da; border-left: 5px solid #dc3545;
    padding: 15px; border-radius: 10px; margin: 15px 0;
}
.success-box {
    background: #d4edda; border-left: 5px solid #28a745;
    padding: 15px; border-radius: 10px; margin: 15px 0;
}
.info-box {
    background: #e7f1ff; border-left: 5px solid #667eea;
    padding: 15px; border-radius: 10px; margin: 15px 0;
}
.info-text { color: #666; font-size: 0.9em; margin-top: 10px; font-style: italic; }
.timestamp { text-align: center; color: white; margin-top: 20px; font-size: 0.9em; }
h3.sub { color: #667eea; margin: 20px 0 10px 0; }
"""


# ============================================================
# AUXILIARES
# ============================================================

def milhar(n):
    return f"{int(n):,}".replace(",", ".")


def variacao_sinal(base, prod):
    """Variação com sinal. O relatório só guarda o valor absoluto, então recalcula."""
    if not base:
        return None
    return (prod - base) / abs(base) * 100


def fmt_var(v):
    return "n/d" if v is None else f"{v:+.1f}%"


def variacao_mediana(m):
    base, prod = m.get("median_baseline"), m.get("median_production")
    if base is None or prod is None:
        return "n/d"
    if abs(base) < 1e-9:
        return f"{base:.3g} → {prod:.3g}"
    return f"{(prod - base) / abs(base) * 100:+.1f}%"


def status_feature(psi):
    if psi > PSI_CRITICO:
        return "🚨", "Crítico", "&lt; 0.25", "color: #dc3545; font-weight: bold;"
    if psi > PSI_ATENCAO:
        return "⚠️", "Atenção", "&lt; 0.25", "color: #fd7e14; font-weight: bold;"
    return "✅", "Normal", "&lt; 0.1", "color: #28a745;"


def encontrar_ultimo_relatorio(versao):
    """Relatório mais recente da versão (pelo timestamp gravado no JSON)."""
    candidatos = []
    for caminho in MODELOS[versao].glob("drift_report_*.json"):
        try:
            with open(caminho, "r", encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if r.get("model_version") == versao and "data_drift" in r:
            candidatos.append((r.get("timestamp", ""), caminho))
    return max(candidatos)[1] if candidatos else None


# ============================================================
# HTML
# ============================================================

def gerar_dashboard_html(report_path):
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    versao = report.get("model_version", "?")
    timestamp = report["timestamp"]
    window_days = report.get("window_days", "?")

    drift_data = report.get("data_drift", {})
    pred_data = report.get("prediction_drift", {})
    perf_data = report.get("operational_performance", {})
    summary = report.get("summary", {})

    warnings = summary.get("warnings", 0)

    # ---------- features ----------
    features_data = []
    for nome, m in drift_data.get("features", {}).items():
        psi = m.get("psi", 0) or 0
        icone, texto, limite, estilo = status_feature(psi)
        features_data.append({
            "name": nome, "psi": psi, "icon": icone, "status": texto,
            "limite": limite, "estilo": estilo, "mediana": variacao_mediana(m),
        })
    features_data.sort(key=lambda x: x["psi"], reverse=True)

    criticas = [f["name"] for f in features_data if f["psi"] > PSI_CRITICO]
    criticas_reais = [f for f in criticas if f not in ATRIBUTOS_CLIENTE]
    so_atributos_cliente = bool(criticas) and not criticas_reais

    # ---------- predições ----------
    prob_base = pred_data.get("mean_proba_baseline", 0) or 0
    prob_prod = pred_data.get("mean_proba_production", 0) or 0
    taxa_base = pred_data.get("fraud_rate_baseline", 0) or 0
    taxa_prod = pred_data.get("fraud_rate_production", 0) or 0
    var_prob = variacao_sinal(prob_base, prob_prod)
    var_taxa = variacao_sinal(taxa_base, taxa_prod)
    var_prob_abs = abs(var_prob) if var_prob is not None else 0

    # ---------- performance ----------
    lat = perf_data.get("latency", {})
    lat_p50, lat_p95, lat_max = lat.get("p50", 0), lat.get("p95", 0), lat.get("max", 0)
    vol = perf_data.get("volume", {})
    total = vol.get("total_predictions", 0)
    por_dia = vol.get("predictions_per_day", 0)

    # ---------- nível geral ----------
    # Com poucas predições a média das probabilidades oscila à toa: não conta como crítico
    amostra_pequena = total < MIN_RECOMENDADO
    pred_critica = var_prob_abs > PRED_CRITICO and not amostra_pequena
    if criticas_reais or pred_critica:
        nivel = "critico"
        status, cor, fundo = "🚨 CRÍTICO", "#dc3545", "#f8d7da"
    elif criticas or warnings > 2 or var_prob_abs > PRED_ATENCAO:
        nivel = "atencao"
        status, cor, fundo = "⚠️ ATENÇÃO", "#fd7e14", "#fff3cd"
    else:
        nivel = "ok"
        status, cor, fundo = "✅ SAUDÁVEL", "#28a745", "#d4edda"

    n_criticos = len(criticas)
    cor_crit = "#dc3545" if n_criticos else "#28a745"
    cor_aviso = "#fd7e14" if warnings else "#28a745"

    h = []
    h.append(f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Monitor de Modelo {versao} - Detecção de Fraude</title>
    <style>{CSS}</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <h1>🛡️ Monitor de Modelo - Detecção de Fraude<span class="version">{versao}</span></h1>
            <p style="color: #666; margin-top: 10px;">Análise dos últimos {window_days} dia(s)</p>
        </div>
        <div class="status-badge" style="background: {fundo}; color: {cor}; border: 3px solid {cor};">{status}</div>
    </div>

    <div class="grid">
        <div class="card">
            <h2>📊 Resumo</h2>
            <div class="metric"><span class="metric-label">Alertas críticos (PSI)</span>
                <span class="metric-value" style="color: {cor_crit}">{n_criticos}</span></div>
            <div class="metric"><span class="metric-label">Avisos</span>
                <span class="metric-value" style="color: {cor_aviso}">{warnings}</span></div>
            <div class="metric"><span class="metric-label">Features monitoradas</span>
                <span class="metric-value">{len(features_data)}</span></div>
        </div>

        <div class="card">
            <h2>🎯 Predições do Modelo</h2>
            <div class="metric"><span class="metric-label">Prob. média de fraude</span>
                <span class="metric-value">{prob_prod * 100:.2f}%</span></div>
            <div class="info-text">Baseline: {prob_base * 100:.2f}% | Mudança: {fmt_var(var_prob)} | <strong>Limite: variação &lt; {PRED_CRITICO}%</strong></div>
            <div class="metric"><span class="metric-label">Taxa de fraude predita</span>
                <span class="metric-value">{taxa_prod * 100:.2f}%</span></div>
            <div class="info-text">Baseline: {taxa_base * 100:.2f}% | Mudança: {fmt_var(var_taxa)}</div>
        </div>

        <div class="card">
            <h2>⚡ Performance</h2>
            <div class="metric"><span class="metric-label">Latência mediana</span>
                <span class="metric-value">{lat_p50:.1f}ms</span></div>
            <div class="info-text">P95: {lat_p95:.1f}ms | Máx: {lat_max:.1f}ms | <strong>Limite: P95 &lt; 1000ms</strong></div>
            <div class="metric"><span class="metric-label">Volume</span>
                <span class="metric-value">{milhar(total)}</span></div>
            <div class="info-text">~{milhar(por_dia)} predições/dia</div>
        </div>
    </div>

    <div class="card">
        <h2>📈 Qualidade dos Dados (Data Drift)</h2>
""")

    if total < MIN_RECOMENDADO:
        h.append(f'<div class="info-box"><strong>ℹ️ Amostra pequena:</strong> só {milhar(total)} predições nesta janela. '
                 f'PSI e KS ficam instáveis com poucas amostras (recomendado: mais de {milhar(MIN_RECOMENDADO)}).</div>')

    if criticas_reais:
        h.append('<div class="danger-box"><strong>🚨 Crítico!</strong> Mudanças significativas em: '
                 + ", ".join(_html.escape(f) for f in criticas_reais)
                 + ". Considere retreinar o modelo.</div>")
    elif so_atributos_cliente:
        h.append('<div class="alert-box"><strong>⚠️ Atenção:</strong> o PSI crítico está só em atributos do cliente ('
                 + ", ".join(_html.escape(f) for f in criticas)
                 + '), que oscilam quando há poucos clientes na janela. As features da transação estão estáveis.</div>')
    elif warnings > 2:
        h.append('<div class="alert-box"><strong>⚠️ Atenção!</strong> Algumas features apresentam mudanças moderadas. Monitore de perto.</div>')
    else:
        h.append('<div class="success-box"><strong>✅ Excelente!</strong> Os dados de entrada estão estáveis. '
                 'O modelo está recebendo dados similares aos do treinamento.</div>')

    h.append("""
        <table class="feature-table">
            <thead><tr>
                <th>Status</th><th>Feature</th><th>PSI</th><th>Limite</th><th>Δ mediana</th>
            </tr></thead>
            <tbody>
""")
    for f in features_data[:12]:
        h.append(f"""                <tr>
                    <td style="font-size: 1.5em;">{f['icon']}</td>
                    <td><strong>{_html.escape(f['name'])}</strong></td>
                    <td>{f['psi']:.3f}</td>
                    <td style="{f['estilo']}">{f['limite']}</td>
                    <td>{f['mediana']}</td>
                </tr>
""")
    h.append("            </tbody>\n        </table>\n")

    ignoradas = drift_data.get("ignoradas", {})
    if ignoradas:
        h.append('<div class="info-text">Ignoradas: '
                 + ", ".join(f"{_html.escape(k)} ({_html.escape(str(v))})" for k, v in ignoradas.items())
                 + "</div>")

    h.append("""
        <div class="info-text" style="margin-top: 20px;">
            <strong>PSI (Population Stability Index):</strong> mede o quanto a distribuição dos dados mudou.<br>
            • PSI &lt; 0.1: sem mudança significativa ✅<br>
            • PSI 0.1-0.25: mudança moderada ⚠️<br>
            • PSI &gt; 0.25: mudança significativa 🚨<br>
            A coluna Δ mediana usa a mediana porque a média é distorcida por outliers
            (ex.: valor_relativo_cliente na 1ª transação do cliente).
        </div>
    </div>

    <div class="card">
        <h2>💡 O que isso significa?</h2>
        <h3 class="sub">🎯 Como está o modelo?</h3>
""")

    if nivel == "ok":
        h.append("""<p style="line-height: 1.6;"><strong style="color: #28a745;">✅ O modelo está funcionando bem!</strong><br><br>
            Os dados recebidos são parecidos com os do treinamento, então as previsões de fraude continuam confiáveis.</p>""")
    elif nivel == "atencao":
        if amostra_pequena and var_prob_abs > PRED_ATENCAO:
            h.append("""<p style="line-height: 1.6;"><strong style="color: #fd7e14;">⚠️ Poucas predições na janela.</strong><br><br>
                A probabilidade média variou bastante, mas com poucas predições (e poucos clientes) essa média oscila
                à toa. Gere mais tráfego e repita a análise antes de concluir que algo mudou.</p>""")
        elif so_atributos_cliente and warnings <= 2 and var_prob_abs <= PRED_ATENCAO:
            h.append("""<p style="line-height: 1.6;"><strong style="color: #fd7e14;">⚠️ Alerta provavelmente causado pela amostra.</strong><br><br>
                Só atributos do cliente (como idade) mudaram, o que é comum com poucos clientes na janela.
                Repita a análise com mais tráfego antes de concluir que algo mudou.</p>""")
        else:
            h.append("""<p style="line-height: 1.6;"><strong style="color: #fd7e14;">⚠️ O modelo precisa de atenção!</strong><br><br>
                Os dados ou as previsões estão mudando em relação ao treinamento. O modelo ainda funciona,
                mas vale monitorar de perto. Se a mudança continuar, pode ser necessário retreinar com dados recentes.</p>""")
    else:
        h.append("""<p style="line-height: 1.6;"><strong style="color: #dc3545;">🚨 O modelo precisa ser reavaliado!</strong><br><br>
            Houve mudança significativa nos dados ou nas previsões desde o treinamento. As previsões podem não ser
            mais confiáveis. Considere retreinar com dados atualizados.</p>""")

    h.append(f"""
        <h3 class="sub">📊 Estatísticas</h3>
        <ul style="line-height: 2; color: #666;">
            <li>De cada <strong>1000 transações</strong>, o modelo prevê <strong>{taxa_prod * 1000:.1f} fraudes</strong></li>
            <li>O modelo responde em mediana em <strong>{lat_p50:.0f} milissegundos</strong></li>
            <li>Foram analisadas <strong>{milhar(total)} transações</strong> nos últimos {window_days} dia(s)</li>
        </ul>

        <h3 class="sub">🔄 Próximos Passos</h3>
        <ul style="line-height: 2; color: #666;">
""")
    if nivel == "ok":
        h.append("            <li>✅ Continue monitorando semanalmente</li>\n")
    if nivel == "atencao":
        h.append("            <li>⚠️ Gere mais tráfego e rode o monitor de novo antes de agir</li>\n")
    if nivel == "critico":
        h.append("            <li>🚨 Investigue as features em alerta e avalie retreinar com dados recentes</li>\n")
    h.append(f"""            <li>📧 Compartilhe este relatório com a equipe técnica</li>
        </ul>
    </div>

    <div class="timestamp">
        Relatório gerado em {datetime.fromisoformat(timestamp).strftime('%d/%m/%Y às %H:%M:%S')}
    </div>
</div>
</body>
</html>
""")
    return "".join(h)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Gera o dashboard HTML do relatório de drift mais recente")
    parser.add_argument("--model", choices=sorted(MODELOS), default="v3", help="Versão do modelo (default: v3)")
    args = parser.parse_args()

    versao = args.model
    pasta = MODELOS[versao]

    if not pasta.exists():
        print(f"❌ Diretório de relatórios não encontrado: {pasta}")
        print(f"   Rode: python -m monitoring.monitor --model {versao} --window 1")
        return 1

    ultimo = encontrar_ultimo_relatorio(versao)
    if ultimo is None:
        print(f"❌ Nenhum relatório da {versao} em {pasta}")
        print(f"   Rode: python -m monitoring.monitor --model {versao} --window 1")
        return 1

    print(f"📊 Gerando dashboard do relatório: {ultimo.name}")
    html = gerar_dashboard_html(ultimo)

    saida = pasta / f"dashboard_{versao}.html"
    with open(saida, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"✅ Dashboard gerado: {saida}")
    print("\n💡 Abra o arquivo no navegador para visualizar.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
