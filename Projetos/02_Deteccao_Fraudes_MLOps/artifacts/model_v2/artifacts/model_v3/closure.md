# Fechamento do Modelo v3

## Objetivo
Eliminar o desalinhamento treino x API medido na v2: a API passa a calcular as features como o treino calcula, guardando o estado de cada cliente.

## Estado final
- Random Forest (`max_depth=10`) com as mesmas 12 features da v2
- API FastAPI **stateful** (`src.api.v3`, porta 8000): `StateManager` + `compute_online_features`, a mesma função do treino
- Log de todas as predições, monitoramento (PSI, KS, prediction drift, latência) e dashboards
- Camada LLM: transações com probabilidade ≥ 0,6 viram um insight (fila em disco, worker em processo separado)
- Imagem Docker (`python:3.10-slim`) que serve a v3 por padrão e a v2 via `APP_MODULE`
- Experimento no MLflow (`Fraud_Detection_v3_local`)

## Decisões
- Mesmas features da v2: a comparação isola o efeito da API
- Treino e API usam a mesma função de features; o teste de replay garante isso
- Estado do cliente em memória, para manter a solução simples
- Limiar explícito de 0,5
- O LLM comenta o alerta; a decisão continua sendo do modelo

## Resultados (limiar 0,5)

| Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0,910 | 0,692 | 0,786 | 0,9965 | 0,8815 |

Em relação à v2: PR-AUC de 0,8815 contra 0,8774. A diferença principal está em produção: a v2 cai para 0,760 de PR-AUC com as features da API, e a v3 mantém o desempenho do treino.

## Validação
- `python -m utils.test_replay_v3`: features e probabilidades idênticas entre API e treino (20 transações, 12 features), inclusive com a API em container
- Tráfego normal: sem alertas nas features por transação (PSI até ~0,01)
- Cenário de drift: detectado (`amount` PSI 0,327, `amount_media_5steps` 0,721, `category_encoded` 0,486, prob. média +171%)
- Latência: mediana de 68 a 76 ms e P95 de 91 a 101 ms (local); mediana de 128 ms e P95 de 191 ms no Docker Desktop

## Limitações conhecidas
- Cold start: na primeira transação do cliente `valor_relativo_cliente` vira 1e6 a 1e9 e `alert_valor` vira 1 (consistente entre treino e API); tratar exige retreinar
- O estado do cliente fica em memória: perde-se ao reiniciar a API e não é compartilhado entre processos
- `age` e `gender_encoded` são atributos do cliente: o PSI deles oscila com poucos clientes; com poucas predições o prediction drift também pode disparar sem mudança real
- Recall de 0,692 no limiar 0,5
- Os insights do LLM são uma leitura dos sinais calculados, não a atribuição real do modelo

## Próximos passos
- Tratar o cold start e retreinar
- Explicabilidade com SHAP
- Pipeline de retreinamento agendado
