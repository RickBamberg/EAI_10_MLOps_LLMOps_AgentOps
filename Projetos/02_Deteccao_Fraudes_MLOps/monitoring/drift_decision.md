# Drift Decision Report — Detecção de Fraudes

Este documento registra a **decisão de manter `data/raw/v2` como marcador de versão** e a
estratégia de validação do monitoramento de drift.

## Contexto

- **Modelo original:** v1 (24 features agregadas sobre o dataset inteiro — enxerga o futuro
  do cliente; não comparável com v2/v3 em produção)
- **Dados:** `data/raw/v2/bs140513_032310_v2.csv` é **idêntico (mesmo hash)** a
  `data/raw/v1/bs140513_032310.csv`

## Decisão (07/10/2026)

O drift descrito em versões anteriores deste documento (aumento de ~1% para ~3% de fraude,
aumento de dispersão em `amount`) **não está nos dados**. O dataset é o mesmo.

Mantivemos `data/raw/v2` como **marcador de versão** (unificar numa pasta só mexeria em
muitos caminhos). O drift **é demonstrado com tráfego sintético**, não com os dados:

```bash
python -m utils.gerar_trafego --model v3 --clientes 20 --cenario drift
```

Esse comando aplica, a partir da metade do histórico de cada cliente, `amount × 2.5` e
20% de categoria trocada para `es_travel`. O monitor enxerga (amount PSI ~0,33,
`amount_media_5steps` PSI ~0,72, `category_encoded` PSI ~0,49, prob. média +171%).

## Como ler o monitoramento

* Normal (sem `--cenario drift`): PSI das features por transação < 0,01 na v3.
Alerta crítico só em `age/gender_encoded` (atributos do cliente, oscilam com
poucos clientes na janela).

* Com drift injetado: PSI alto nas features de valor e categoria; prediction drift
detectado; diagnóstico detalhado no relatório.

* v2 (stateless): mesmo em tráfego normal, o monitor acusa PSI de 12,0 em
`qtd_transacoes` e 10,7 em `primeira_tx_merchant` — é o desalinhamento treino x API
(ver `doc/v2/desalinhamento_treino_vs_api.json`), não drift de dados.