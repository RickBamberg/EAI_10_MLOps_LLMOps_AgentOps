"""
Monitoramento de Drift - modelos v2 e v3
Execução (da raiz do projeto):
    python -m monitoring.monitor --model v3 --window 7     (padrão: v3)
    python -m monitoring.monitor --model v2 --window 7

Compara o log de produção da API (monitoring/logs/prediction_log.csv, filtrado pela
versão do modelo) com os artefatos gerados no treino:
  - reference_features_<versão>.csv  -> PSI e KS por feature
  - baseline_<versão>.json           -> drift das predições
Treino: python -m src.training.train_v3  |  python -m src.models.v2.train
"""

import os
import json
import math
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from monitoring.features_config import FEATURES_ESTAVEIS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(BASE_DIR, "monitoring", "logs", "prediction_log.csv")
REPORT_DIR_BASE = os.path.join(BASE_DIR, "monitoring", "reports")

# Artefatos de cada versão. Os relatórios da v2 vão para uma subpasta, para não
# se misturarem com os da v3 nos dashboards.
MODELOS = {
    "v3": {
        "baseline": os.path.join(BASE_DIR, "monitoring", "baseline", "baseline_v3.json"),
        "reference": os.path.join(BASE_DIR, "artifacts", "model_v3", "reference_features_v3.csv"),
        "report_dir": REPORT_DIR_BASE,
        "treino": "python -m src.training.train_v3",
    },
    "v2": {
        "baseline": os.path.join(BASE_DIR, "monitoring", "baseline", "baseline_v2.json"),
        "reference": os.path.join(BASE_DIR, "artifacts", "model_v2", "reference_features_v2.csv"),
        "report_dir": os.path.join(REPORT_DIR_BASE, "v2"),
        "treino": "python -m src.models.v2.train",
    },
}

LIMITE_DISCRETA = 20     # features com até 20 valores distintos são tratadas como discretas
PSI_ATENCAO = 0.10
PSI_CRITICO = 0.25
AMOSTRA_RECOMENDADA = 1000   # abaixo disso PSI/KS e o prediction drift ficam instáveis
ATRIBUTOS_CLIENTE = {"age", "gender_encoded"}   # do cliente, não da transação: oscilam com poucos clientes


# ============================================================
# PSI
# ============================================================

def _psi(ref_dist, prod_dist, eps=1e-4):
    """PSI a partir de duas distribuições (proporções) já alinhadas por faixa/categoria."""
    ref_dist = np.where(ref_dist == 0, eps, ref_dist)
    prod_dist = np.where(prod_dist == 0, eps, prod_dist)
    return float(np.sum((prod_dist - ref_dist) * np.log(prod_dist / ref_dist)))


def psi_continuo(ref, prod, bins=10):
    """
    PSI por faixas de percentil da referência.
    As faixas das pontas são abertas: valores de produção fora do intervalo
    da referência entram na primeira/última faixa (antes eram descartados).
    """
    cortes = np.unique(np.percentile(ref, np.linspace(0, 100, bins + 1)[1:-1]))
    if len(cortes) == 0:
        return 0.0
    n_faixas = len(cortes) + 1
    ref_dist = np.bincount(np.searchsorted(cortes, ref, side="right"), minlength=n_faixas) / len(ref)
    prod_dist = np.bincount(np.searchsorted(cortes, prod, side="right"), minlength=n_faixas) / len(prod)
    return _psi(ref_dist, prod_dist)


def psi_discreto(ref, prod):
    """
    PSI por valor, para features binárias/categóricas (alert_*, age, *_encoded...).
    Com faixas de percentil essas features viravam uma faixa só e o PSI dava sempre 0.
    Valor que só aparece em produção (ex.: categoria desconhecida = -1) pesa no PSI.
    """
    valores = np.union1d(np.unique(ref), np.unique(prod))
    ref_dist = np.array([(ref == v).mean() for v in valores])
    prod_dist = np.array([(prod == v).mean() for v in valores])
    return _psi(ref_dist, prod_dist)


def variacao_sinal_pct(base, prod):
    """Variação percentual com sinal: (prod-base)/|base|. Se a base é 0 a razão não existe:
    devolve ±100 quando há mudança e 0 quando não há (evita percentuais absurdos)."""
    diff = prod - base
    if abs(base) < 1e-9:
        return math.copysign(100.0, diff) if abs(diff) > 1e-9 else 0.0
    return diff / abs(base) * 100


def variacao_pct(base, prod):
    """Variação percentual em módulo |prod-base|/|base| (o que os relatórios sempre gravaram)."""
    return abs(variacao_sinal_pct(base, prod))


def tipo_feature(ref_values):
    n = len(np.unique(ref_values))
    if n <= 1:
        return "constante"
    if n <= LIMITE_DISCRETA:
        return "discreta"
    return "continua"


# ============================================================
# CARGA DE DADOS
# ============================================================

def carregar_baseline(cfg):
    if not os.path.exists(cfg["baseline"]):
        raise FileNotFoundError(
            f"Baseline não encontrado: {cfg['baseline']}. Rode: {cfg['treino']}"
        )
    with open(cfg["baseline"], 'r') as f:
        return json.load(f)


def carregar_reference_features(cfg):
    """Amostra das features do treino, usada como referência no PSI/KS."""
    if not os.path.exists(cfg["reference"]):
        raise FileNotFoundError(
            f"Referência não encontrada: {cfg['reference']}. Rode: {cfg['treino']}"
        )
    df = pd.read_csv(cfg["reference"])
    print(f"📂 Referência carregada: {df.shape[0]} registros, {df.shape[1]} features")
    return df


def carregar_logs_producao(versao, dias=7):
    if not os.path.exists(LOG_PATH):
        raise FileNotFoundError(f"Log de predições não encontrado: {LOG_PATH}")

    df = pd.read_csv(LOG_PATH, low_memory=False)

    # O log pode ter linhas de outras versões do modelo
    if 'model_version' in df.columns:
        df = df[df['model_version'] == versao]

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    cutoff_date = datetime.now() - timedelta(days=dias)
    df_recente = df[df['timestamp'] >= cutoff_date].copy()

    print(f"📊 {len(df_recente)} predições ({versao}) nos últimos {dias} dias")
    if len(df_recente) > 0:
        print(f"   Período: {df_recente['timestamp'].min()} até {df_recente['timestamp'].max()}")

    return df_recente


# ============================================================
# DATA DRIFT
# ============================================================

def monitorar_data_drift(df_prod, df_reference):
    drift_results = {'features': {}, 'alertas': [], 'ignoradas': {}}

    features = [
        f for f in FEATURES_ESTAVEIS
        if f in df_reference.columns and f in df_prod.columns
    ]
    ausentes = [f for f in FEATURES_ESTAVEIS if f not in features]
    if ausentes:
        print(f"⚠️  Features ausentes na referência ou no log: {ausentes}")

    print("\n" + "=" * 60)
    print("📈 DATA DRIFT - Mudanças nas Features")
    print(f"   Referência: {len(df_reference)} amostras de treino")
    print(f"   Produção  : {len(df_prod)} predições")
    print("=" * 60)

    for feature in features:
        ref = df_reference[feature].dropna().values
        prod = df_prod[feature].dropna().values

        if len(ref) == 0 or len(prod) == 0:
            continue

        tipo = tipo_feature(ref)

        if tipo == "constante":
            # Sem variação no treino: PSI não faz sentido
            drift_results['ignoradas'][feature] = "constante no treino"
            print(f"➖ {feature:25s} | constante no treino (ignorada)")
            continue

        psi = psi_discreto(ref, prod) if tipo == "discreta" else psi_continuo(ref, prod)
        ks_stat, p_value = stats.ks_2samp(ref, prod)

        base_mean, prod_mean = float(ref.mean()), float(prod.mean())
        base_med, prod_med = float(np.median(ref)), float(np.median(prod))
        mean_change_pct = variacao_pct(base_mean, prod_mean)
        # A média é distorcida por outliers (ex.: valor_relativo_cliente na 1ª transação do
        # cliente); a variação da mediana é a leitura confiável
        median_change_pct = variacao_pct(base_med, prod_med)

        drift_results['features'][feature] = {
            'tipo': tipo,
            'psi': psi,
            'ks_statistic': float(ks_stat),
            'ks_pvalue': float(p_value),
            'mean_baseline': base_mean,
            'mean_production': prod_mean,
            'mean_change_pct': mean_change_pct,
            'median_baseline': base_med,
            'median_production': prod_med,
            'median_change_pct': median_change_pct
        }

        status = "✅"
        if psi > PSI_CRITICO:
            status = "🚨 CRÍTICO"
            drift_results['alertas'].append(f"{feature}: PSI={psi:.3f}")
        elif psi > PSI_ATENCAO:
            status = "⚠️  ATENÇÃO"

        if abs(base_med) < 1e-9:
            delta = f"mediana {base_med:.3g} -> {prod_med:.3g}"
        else:
            delta = f"Δ mediana: {(prod_med - base_med) / abs(base_med) * 100:+.1f}%"
        print(f"{status} {feature:25s} [{tipo:8s}] | PSI: {psi:.3f} | {delta}")
        if psi > PSI_CRITICO and feature in ATRIBUTOS_CLIENTE:
            print("   ℹ️  atributo do cliente (não da transação): o PSI oscila com poucos clientes na janela")

    return drift_results


# ============================================================
# PREDICTION DRIFT
# ============================================================

def diagnosticar_prediction_drift(df_prod, baseline):
    """Investiga as causas raiz do drift nas predições"""
    print("\n" + "=" * 60)
    print("🔬 DIAGNÓSTICO DE DRIFT - Investigando Causas")
    print("=" * 60)

    proba_prod = df_prod['probability'].values
    base_pred = baseline['predictions']

    diagnostico = {}

    # 1. Distribuição das predições
    print("\n📊 Distribuição das Probabilidades:")
    percentis_prod = {
        'p10': np.percentile(proba_prod, 10),
        'p25': np.percentile(proba_prod, 25),
        'p50': np.percentile(proba_prod, 50),
        'p75': np.percentile(proba_prod, 75),
        'p90': np.percentile(proba_prod, 90),
        'p95': np.percentile(proba_prod, 95),
        'p99': np.percentile(proba_prod, 99)
    }

    baseline_p50 = base_pred.get('q50', base_pred.get('mean_proba', 0))
    baseline_p90 = base_pred.get('q90', baseline_p50 * 2)

    print(f"   Baseline | P50: {baseline_p50:.4f} | P90: {baseline_p90:.4f}")
    print(f"   Produção | P50: {percentis_prod['p50']:.4f} | P90: {percentis_prod['p90']:.4f}")

    diagnostico['distribuicao'] = percentis_prod

    # 2. Faixas de risco
    print("\n🎯 Segmentação por Faixas de Risco:")
    faixas = {
        'Baixo risco (< 0.1)': (proba_prod < 0.1).sum(),
        'Risco moderado (0.1-0.3)': ((proba_prod >= 0.1) & (proba_prod < 0.3)).sum(),
        'Risco alto (0.3-0.7)': ((proba_prod >= 0.3) & (proba_prod < 0.7)).sum(),
        'Risco crítico (≥ 0.7)': (proba_prod >= 0.7).sum()
    }
    for faixa, count in faixas.items():
        pct = count / len(proba_prod) * 100
        print(f"   {faixa:30s}: {count:5d} ({pct:5.1f}%)")

    diagnostico['faixas_risco'] = faixas

    # 3. Features associadas a probabilidades mais altas
    print("\n🔍 Features com maior efeito na probabilidade:")
    features_suspeitas = []

    for feature in FEATURES_ESTAVEIS:
        if feature not in df_prod.columns:
            continue
        try:
            q75 = df_prod[feature].quantile(0.75)
            proba_q4 = df_prod[df_prod[feature] >= q75]['probability'].mean()
            proba_q1_3 = df_prod[df_prod[feature] < q75]['probability'].mean()
            diff = abs(proba_q4 - proba_q1_3)
            if diff > 0.05:
                features_suspeitas.append({
                    'feature': feature,
                    'diff': diff,
                    'proba_q4': proba_q4,
                    'proba_q1_3': proba_q1_3
                })
        except Exception:
            continue

    features_suspeitas = sorted(features_suspeitas, key=lambda x: x['diff'], reverse=True)

    if features_suspeitas:
        for item in features_suspeitas[:5]:
            print(f"   • {item['feature']:25s}: Q4 prob={item['proba_q4']:.4f} vs Q1-3 prob={item['proba_q1_3']:.4f} (Δ {item['diff']:.4f})")
    else:
        print("   Nenhuma feature com efeito significativo identificada")

    diagnostico['features_suspeitas'] = features_suspeitas[:5]

    # 4. Análise temporal
    if 'timestamp' in df_prod.columns:
        print("\n📅 Análise Temporal:")
        df_prod = df_prod.copy()
        df_prod['timestamp'] = pd.to_datetime(df_prod['timestamp'])
        df_prod['dia'] = df_prod['timestamp'].dt.date

        proba_por_dia = df_prod.groupby('dia')['probability'].agg(['mean', 'count'])

        if len(proba_por_dia) > 1:
            primeira_metade = proba_por_dia.iloc[:len(proba_por_dia) // 2]['mean'].mean()
            segunda_metade = proba_por_dia.iloc[len(proba_por_dia) // 2:]['mean'].mean()
            mudanca_temporal = ((segunda_metade - primeira_metade) / primeira_metade) * 100

            print(f"   1ª metade do período: {primeira_metade:.4f}")
            print(f"   2ª metade do período: {segunda_metade:.4f}")

            if abs(mudanca_temporal) > 10:
                print(f"   ⚠️  Tendência temporal: {mudanca_temporal:+.1f}%")
                diagnostico['tendencia_temporal'] = float(mudanca_temporal)
            else:
                print("   ✅ Probabilidades estáveis ao longo do tempo")
        else:
            print("   Apenas 1 dia de dados: sem análise de tendência")

    # 5. Conclusão
    print("\n💡 Conclusões:")
    mean_proba = proba_prod.mean()
    baseline_mean = base_pred['mean_proba']

    if mean_proba > baseline_mean * 3:
        print("   🚨 Drift severo detectado (prob. média acima de 3x o baseline)")
        print("   Possíveis causas:")
        print("      • População de clientes mudou (mais clientes veteranos)")
        print("      • Dados de produção representam período diferente do treino")
        print("      • Concentração de transações de alto risco")
        print("   Recomendação: Investigar features_suspeitas e considerar retreinamento")
    elif mean_proba > baseline_mean * 1.5:
        print("   ⚠️  Drift moderado detectado (prob. média acima de 1,5x o baseline)")
        print("   Possível causa: Mudança gradual no perfil dos dados")
        print("   Recomendação: Monitorar de perto, retreinar em 30 dias")
    elif mean_proba < baseline_mean * 0.5:
        print("   ⚠️  Queda relevante detectada (prob. média abaixo de 0,5x o baseline)")
        print("   Possíveis causas:")
        print("      • Poucas predições ou poucos clientes na janela (amostra pequena)")
        print("      • Menos transações de alto risco no período")
        print("      • Perfil dos clientes diferente do treino")
        print("   Recomendação: Conferir o tamanho da amostra e repetir com mais tráfego")
    else:
        print("   ✅ Drift dentro do esperado")

    return diagnostico


def monitorar_prediction_drift(df_prod, baseline):
    print("\n" + "=" * 60)
    print("🎯 PREDICTION DRIFT")
    print("=" * 60)

    if 'probability' not in df_prod.columns:
        print("⚠️  Coluna 'probability' não encontrada")
        return {}

    proba_prod = df_prod['probability'].values
    base_pred = baseline['predictions']

    mean_proba = proba_prod.mean()
    fraud_rate = (proba_prod >= 0.5).mean()

    n_predicoes = len(proba_prod)
    amostra_pequena = n_predicoes < AMOSTRA_RECOMENDADA

    # Com sinal (para ler o sentido) e em módulo (os limites valem para subida e queda)
    mean_change_sinal = variacao_sinal_pct(base_pred['mean_proba'], mean_proba)
    fraud_rate_change_sinal = variacao_sinal_pct(base_pred['fraud_pred_rate'], fraud_rate)
    mean_change = abs(mean_change_sinal)
    fraud_rate_change = abs(fraud_rate_change_sinal)

    pred_results = {
        'mean_proba_baseline': base_pred['mean_proba'],
        'mean_proba_production': float(mean_proba),
        'mean_proba_change_pct': float(mean_change),
        'mean_proba_change_signed_pct': float(mean_change_sinal),
        'fraud_rate_baseline': base_pred['fraud_pred_rate'],
        'fraud_rate_production': float(fraud_rate),
        'fraud_rate_change_pct': float(fraud_rate_change),
        'fraud_rate_change_signed_pct': float(fraud_rate_change_sinal),
        'n_predicoes': int(n_predicoes),
        'amostra_pequena': bool(amostra_pequena)
    }

    print(f"Prob Média : {mean_proba:.4f}  (baseline: {base_pred['mean_proba']:.4f}) | Δ {mean_change_sinal:+.1f}%")
    print(f"Taxa Fraude: {fraud_rate:.4f}  (baseline: {base_pred['fraud_pred_rate']:.4f}) | Δ {fraud_rate_change_sinal:+.1f}%")

    if mean_change > 50:
        diagnostico = diagnosticar_prediction_drift(df_prod, baseline)
        pred_results['diagnostico'] = diagnostico
        if amostra_pequena:
            # Com poucas predições (e poucos clientes) a média oscila à toa: não é alerta crítico
            pred_results['alerta'] = (f"Média mudou {mean_change_sinal:+.1f}%, mas só há {n_predicoes} predições "
                                      f"(recomendado: >{AMOSTRA_RECOMENDADA}): variação indicativa, não conclusiva")
            print(f"\n⚠️  ATENÇÃO (amostra pequena): {pred_results['alerta']}")
        else:
            print(f"\n🚨 ALERTA CRÍTICO: Drift de {mean_change_sinal:+.1f}% - Ver diagnóstico acima")
    elif mean_change > 20:
        pred_results['alerta'] = f"Média mudou {mean_change_sinal:+.1f}%"
        print(f"⚠️  ATENÇÃO: {pred_results['alerta']}")
    else:
        print("✅ Predições estáveis")

    return pred_results


# ============================================================
# PERFORMANCE OPERACIONAL
# ============================================================

def monitorar_performance_operacional(df_prod, dias):
    print("\n" + "=" * 60)
    print("⚡ PERFORMANCE OPERACIONAL")
    print("=" * 60)

    perf_results = {}

    if 'latency_ms' in df_prod.columns:
        latency = df_prod['latency_ms']
        perf_results['latency'] = {
            'mean': float(latency.mean()),
            'p50': float(latency.quantile(0.5)),
            'p95': float(latency.quantile(0.95)),
            'p99': float(latency.quantile(0.99)),
            'max': float(latency.max())
        }
        print(f"Latência (ms): Média={latency.mean():.1f} | P95={latency.quantile(0.95):.1f} | Máx={latency.max():.1f}")

        # O alerta usa mediana e P95: um único outlier (ex.: processo pausado) distorce a média
        if latency.quantile(0.95) > 1000:
            print("🚨 ALERTA: P95 de latência > 1s")
        elif latency.median() > 500:
            print("⚠️  ATENÇÃO: mediana de latência > 500ms")
        if latency.max() > 10000:
            print(f"ℹ️  Há requisição isolada de {latency.max() / 1000:.1f}s (outlier; ver o log)")

    perf_results['volume'] = {
        'total_predictions': len(df_prod),
        'predictions_per_day': round(len(df_prod) / max(dias, 1), 1)
    }
    print(f"Volume: {len(df_prod)} predições (~{len(df_prod) / max(dias, 1):.0f} por dia)")

    return perf_results


# ============================================================
# RELATÓRIO
# ============================================================

def convert_to_serializable(obj):
    """Converte tipos numpy para tipos Python nativos para serialização JSON"""
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    return obj


def gerar_relatorio(drift_results, pred_results, perf_results, dias, versao, cfg):
    report_dir = cfg["report_dir"]
    os.makedirs(report_dir, exist_ok=True)

    report = {
        'timestamp': datetime.now().isoformat(),
        'model_version': versao,
        'window_days': dias,
        'data_drift': drift_results,
        'prediction_drift': pred_results,
        'operational_performance': perf_results,
        'summary': {
            'small_sample': perf_results.get('volume', {}).get('total_predictions', 0) < AMOSTRA_RECOMENDADA,
            'critical_alerts': len(drift_results.get('alertas', [])),
            'warnings': len([
                f for f, v in drift_results.get('features', {}).items()
                if PSI_ATENCAO < v.get('psi', 0) <= PSI_CRITICO
            ])
        }
    }

    report = convert_to_serializable(report)

    report_filename = f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path = os.path.join(report_dir, report_filename)

    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print(f"📄 Relatório: {report_path}")
    print("=" * 60)
    print("\n🎯 RESUMO:")
    print(f"   • Alertas críticos : {report['summary']['critical_alerts']}")
    print(f"   • Avisos            : {report['summary']['warnings']}")

    return report


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Monitoramento de Drift dos modelos v2 e v3')
    parser.add_argument('--model', choices=sorted(MODELOS), default='v3', help='Versão do modelo (default: v3)')
    parser.add_argument('--window', type=int, default=7, help='Janela de dias (default: 7)')
    args = parser.parse_args()

    versao = args.model
    cfg = MODELOS[versao]

    print(f"🔍 MONITORAMENTO DE DRIFT - Modelo {versao}")
    print(f"📅 Analisando últimos {args.window} dias\n")

    try:
        baseline = carregar_baseline(cfg)
        df_reference = carregar_reference_features(cfg)
        df_prod = carregar_logs_producao(versao, dias=args.window)

        if len(df_prod) == 0:
            print("❌ Nenhuma predição na janela. Nada a monitorar.")
            return 1

        if len(df_prod) < AMOSTRA_RECOMENDADA:
            print(f"⚠️  AVISO: Apenas {len(df_prod)} predições. PSI, KS e o prediction drift ficam instáveis "
                  f"com poucas amostras (recomendado: >{AMOSTRA_RECOMENDADA})")

        drift = monitorar_data_drift(df_prod, df_reference)
        pred = monitorar_prediction_drift(df_prod, baseline)
        perf = monitorar_performance_operacional(df_prod, args.window)

        gerar_relatorio(drift, pred, perf, args.window, versao, cfg)

    except FileNotFoundError as e:
        print(f"❌ ERRO: {e}")
        return 1
    except Exception as e:
        print(f"❌ ERRO: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
