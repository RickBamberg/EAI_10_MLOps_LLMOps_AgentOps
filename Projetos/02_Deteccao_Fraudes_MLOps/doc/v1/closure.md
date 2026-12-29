# Fechamento do Modelo v1

## Objetivo
Detecção de fraudes bancárias em transações simuladas (BankSim).

## Modelo escolhido
Random Forest Classifier (`class_weight='balanced'`), executado em lote (batch).

## Justificativa
- Melhor equilíbrio entre recall e precisão
- Boa estabilidade
- Baixo risco de overfitting

## Resultados (limiar 0,5)

| Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|
| 0,725 | 0,875 | 0,793 | 0,998 |

O Gradient Boosting teve F1 e precisão melhores nos testes da época, com inferência mais lenta, ainda dentro do SLA de um processamento batch (ver `model_info.yaml`).

## Limitações conhecidas
- Dados altamente desbalanceados
- Modelo treinado em dados sintéticos
- Possível degradação em novos períodos
- As 24 features agregadas são calculadas sobre o dataset inteiro e usam o histórico futuro do cliente: servem para experimentação offline, mas não existem em produção
- O recall alto vem em parte do limiar 0,5 com `class_weight='balanced'`; por isso a v1 não é comparável diretamente com v2 e v3 (compare pela PR-AUC e no mesmo conjunto de teste)

## Decisões
- A v1 não tem API nem monitoramento
- Os artefatos (`model.pkl`, `scaler.pkl`, `encoders.pkl`, `features.pkl`) foram persistidos e validados

## Desfecho
A v1 fechou a fase de experimentação. As limitações acima motivaram a v2 (12 features estáveis, calculadas com o histórico do cliente) e a v3 (API com estado do cliente). O monitoramento de drift foi implementado a partir da v2.
