# Fechamento do Modelo v2

## Objetivo
Corrigir a principal limitação da v1: trocar as features que enxergam o futuro do cliente por 12 features estáveis, calculadas com o histórico do cliente, e servir o modelo por uma API com monitoramento.

## Estado final
- Random Forest (`max_depth=15`, `min_samples_leaf=5`) com 12 features (`monitoring/features_config.py`)
- Sem scaler: o modelo não usa escala
- API FastAPI **stateless** (`src.api.v2`, porta 8001)
- Monitoramento: baseline, amostra de referência (50 mil linhas), PSI, KS e relatórios em `monitoring/reports/v2/`
- Experimentos no MLflow (`Fraud_Detection_v2`, `Fraud_Detection_v2_Monitoring`)

## Decisões
- `step` fora das features, de propósito (depende da janela de tempo)
- Features estáveis, calculadas com o histórico do cliente no treino
- API sem estado, com features aproximadas, para manter a implantação simples
- Limiar explícito de 0,5
- Artefatos imutáveis (`model_v2.pkl`, `encoders_v2.pkl`, `reference_features_v2.csv`)

## Resultados (limiar 0,5)

| Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0,926 | 0,690 | 0,791 | 0,9961 | 0,8774 |

## Limitação central: desalinhamento treino x API
A API stateless não tem o histórico do cliente e aproxima as features (por exemplo, `qtd_transacoes` e `primeira_tx_merchant`). Servindo o mesmo modelo com as features da API:

| | Features do treino | Features da API |
|---|---|---|
| PR-AUC | 0,877 | 0,760 |
| Precision | 0,926 | 0,780 |
| Recall | 0,690 | 0,667 |

Os falsos positivos ficam cerca de 3,4 vezes maiores (`doc/v2/desalinhamento_treino_vs_api.json`). O monitoramento também enxerga o problema: com tráfego normal, a v2 acusa PSI de 12,0 em `qtd_transacoes` e de 10,7 em `primeira_tx_merchant`.

## Outras limitações
- Cold start: na primeira transação do cliente, `valor_relativo_cliente` vira 1e6 a 1e9 e `alert_valor` vira 1 (consistente entre treino e API, mas distorce o baseline)
- `data/raw/v2` é idêntico à v1: o drift descrito em `monitoring/drift_decision.md` não está nos dados

## Desfecho
Superada pela **v3**, que mantém as mesmas 12 features mas calcula as da API com a mesma função do treino (`compute_online_features`) e um estado por cliente. A v2 continua disponível (porta 8001) como referência do desalinhamento e para comparação de monitoramento.
