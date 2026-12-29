# Estrutura do Projeto — Detecção de Fraudes MLOps

Mapa de pastas e arquivos do projeto, gerado a partir da árvore real em 07/10/2026 (depois da limpeza para `legacy/`). Para o contexto técnico, veja `AGENT_CONTEXT.md`; para a visão geral, `README.md`.

Legenda: ✅ ativo · ⚠️ não revisado ou desatualizado · 🗄️ legado (`legacy/`)

---

## 📁 Árvore principal

```
Deteccao_Fraudes_MLOps/
├── README.md                         # ✅ visão geral e como usar
├── AGENT_CONTEXT.md                  # ✅ contexto técnico para continuar o projeto
├── PROJECT_STRUCTURE.md              # ✅ este arquivo
├── roadmap.md                        # ✅ fases do projeto
├── Dockerfile                        # ✅ API v3 por padrão (v2 via APP_MODULE); validado
├── .dockerignore                     # ✅ mantém dados, notebooks, legacy e logs fora da imagem
├── .gitignore                        # ✅ segredos, caches, logs e relatórios gerados, mlruns
├── requirements.txt                  # ✅ API e monitor (usado pela imagem Docker)
├── requirements-dev.txt              # ✅ tudo: treino, dashboards, LLM
│
├── artifacts/                        # modelos e amostras de referência, por versão
│   ├── model_v1/                     # model.pkl, scaler.pkl, encoders.pkl, features.pkl
│   │   └── model_info.yaml, closure.md                    # ✅ atualizados
│   ├── model_v2/                     # model_v2.pkl, encoders_v2.pkl, reference_features_v2.csv
│   │   └── confusion_matrix.png, model_info.yaml, closure.md   # yaml e md ✅ atualizados
│   └── model_v3/                     # model_v3.pkl, encoders_v3.pkl, reference_features_v3.csv
│       └── model_info.yaml, closure.md                # ✅
│
├── data/
│   ├── raw/v1/                       # bs140513_032310.csv, metadata.yaml, stats.yaml
│   ├── raw/v2/                       # bs140513_032310_v2.csv (idêntico ao v1), metadata.yaml, stats.yaml
│   ├── inference/v1/                 # input_sample.csv, output_sample.csv, output_predictions.csv
│   └── temp/                         # sample_data.csv, scaler.pkl
│
├── doc/
│   ├── v1/                           # Dashboard_Fraudes.png, Relatorio_Fraudes_20251227.csv
│   └── v2/                           # desalinhamento_treino_vs_api.json (experimento v2 → v3)
│
├── monitoring/                       # monitoramento em produção
│   ├── __init__.py
│   ├── features_config.py            # ✅ FEATURES_ESTAVEIS (12 features)
│   ├── state_manager.py              # ✅ estado do cliente
│   ├── online_features.py            # ✅ compute_online_features (treino e API v3)
│   ├── psi.py                        # ✅ PSI contínuo e discreto
│   ├── monitor.py                    # ✅ monitor (--model v2|v3, --window N)
│   ├── drift_decision.md             # ⚠️ desatualizado
│   ├── baseline/                     # baseline_v2.json, baseline_v3.json
│   ├── dashboard/                    # dashboard_app.py (Streamlit), generate_dashboard.py (HTML)
│   ├── logs/                         # prediction_log.csv e arquivados, llm_*.json (ver abaixo)
│   └── reports/                      # drift_report_*.json (v3), dashboard_v3.html
│       └── v2/                       # drift_report_*.json da v2
│   (logs/ e reports/ têm .gitkeep; o conteúdo gerado fica fora do Git)
│
├── notebooks/                        # análises exploratórias e relatório para auditoria
│
├── src/
│   ├── api/v2/                       # ✅ API stateless (main.py, model_loader.py, schemas.py)
│   ├── api/v3/                       # ✅ API com estado do cliente + gatilho LLM
│   ├── config/model.yaml
│   ├── data/load_data.py             # carregamento e limpeza do BankSim
│   ├── eda/eda_basic.py
│   ├── features/
│   │   ├── v1/                       # features agregadas da v1 (customer, local, merchant, step, pipeline)
│   │   └── v2/                       # build_features.py (treino), build_features_api.py (API v2)
│   ├── inference/
│   │   ├── v1/predict.py             # ✅ batch da v1
│   │   └── v2/predict.py             # ⚠️ não revisado
│   ├── llm/                          # camada LLM
│   │   ├── llm_queue.py              # ✅ fila em disco
│   │   ├── llm_worker.py             # ✅ worker (processo separado)
│   │   ├── deepseek_client.py        # ✅ prompt e chamada à API
│   │   └── dashboard.py              # ⚠️ não revisado
│   ├── models/
│   │   ├── v1/                       # base_model, build_artifacts, evaluate, pipeline, scaler, train_gb|lr|rf
│   │   └── v2/train.py               # ✅ treino da v2
│   └── training/train_v3.py          # ✅ treino da v3
│
├── utils/                            # ✅ só gerar_trafego, test_replay_v3, experimento_desalinhamento_v2
├── legacy/                           # 🗄️ código substituído (ver abaixo)
└── mlruns/                           # MLflow tracking
```

---

## 🔀 O que cada versão usa

| | v1 | v2 | v3 |
|---|---|---|---|
| Features | `src/features/v1/` (24 agregadas no dataset inteiro) | `monitoring/features_config.py` + `src/features/v2/build_features.py` (treino); `build_features_api.py` (API, aproximadas) | `monitoring/online_features.py` + `state_manager.py` (treino e API) |
| Treino | `src/models/v1/build_artifacts.py` | `src/models/v2/train.py` | `src/training/train_v3.py` |
| Artefatos | `artifacts/model_v1/` | `artifacts/model_v2/` | `artifacts/model_v3/` |
| Execução | `src/inference/v1/predict.py` (batch) | `src/api/v2/` | `src/api/v3/` |
| Baseline | n/a (sem monitoramento) | `monitoring/baseline/baseline_v2.json` | `monitoring/baseline/baseline_v3.json` |
| Relatórios | n/a | `monitoring/reports/v2/` | `monitoring/reports/` |

---

## 🛠️ `utils/`

Só as ferramentas atuais; os scripts de teste da execução do projeto foram para `legacy/utils/`.

| Arquivo | Uso |
|---|---|
| `gerar_trafego.py` | Envia clientes completos à API e mostra métricas do lote |
| `test_replay_v3.py` | Confirma que treino e API da v3 produzem as mesmas features |
| `experimento_desalinhamento_v2.py` | Mede o desalinhamento treino x API da v2 |

---

## 🗄️ `legacy/`

Código substituído, mantido para consulta. Nada ativo o importa (os itens movidos na limpeza de 07/10/2026 foram verificados com `grep` antes).

| Pasta | Conteúdo | Substituído por |
|---|---|---|
| `legacy/api_v1/` | Rascunho de API da "v1" (cópia quebrada da v2) | A v1 é batch (`src/inference/v1/predict.py`) |
| `legacy/models_v2/` | `build_artifacts`, `evaluate`, `pipeline`, `scaler` (cópias da v1) | `src/models/v2/train.py` |
| `legacy/train_v2.py` | Treino antigo da v2 | `src/training/train_v3.py` |
| `legacy/monitor.py` | Monitor antigo (lê `baseline_stats.json`) | `monitoring/monitor.py` |
| `legacy/monitoring/` | `feature_engine`, `monitor_drift`, `monitor_runner`, `alerting`, `drift_analysis`, `monitor_v2|v3|v4` | `monitoring/monitor.py` e a cadeia online |
| `legacy/dashboards/` | `streamlit_app.py`, `visualize_drift.py`, `dashboard_enhanced.py` | `monitoring/dashboard/dashboard_app.py` (abas Distribuições e Insights LLM) |
| `legacy/baseline/` | `baseline_stats.json` | `baseline_v2.json` e `baseline_v3.json` |
| `legacy/config/` | `config_cl.py` | n/a |
| `legacy/utils/` | `simulate_requests*.py` (apontam para `model.pkl`); testes e diagnósticos da execução do projeto (`test_*.py`, `test_curl.sh`, `check_*.py`, `view_*.py`, `force_llm_test.py`, `analyze_model_patterns.py`); `llm_worker_deepseek.py` (versão anterior do worker); `features_config.py` (duplicata); `generate_historical_data.py` e `simulate_fraud.py` (geração de dados com drift); notebooks `Build_artf*.ipynb` | `utils/gerar_trafego.py`, `test_replay_v3.py`, `experimento_desalinhamento_v2.py` |

---

## 🧾 Arquivos gerados em execução

| Caminho | Quem gera | Observação |
|---|---|---|
| `monitoring/logs/prediction_log.csv` | APIs v2 e v3 | Log atual; todas as versões gravam aqui, com `model_version` |
| `monitoring/logs/prediction_log_<data>_<hora>.csv` | `gerar_trafego.py` | Log arquivado a cada lote. **Manter nesta pasta**: o dashboard liga insights do LLM às versões lendo `prediction_log*.csv` aqui |
| `monitoring/logs/llm_queue.json`, `llm_insights.json`, `processed_llm_ids.txt` | API v3 e `llm_worker.py` | Fila, insights e IDs já processados |
| `monitoring/reports/drift_report_*.json` | `monitor.py` | Um por execução (v2 em `reports/v2/`) |
| `monitoring/reports/dashboard_v3.html` | `generate_dashboard.py` | Dashboard estático da v3 |
| `mlruns/` | `train_v3.py` e treinos | Experimentos MLflow |

Os 8 relatórios de fevereiro/2026 em `monitoring/reports/` são da cadeia antiga (sem `model_version`); os dashboards os ignoram.

---

## 🔎 Ainda por classificar

- **Arquivos soltos na raiz** (`buscar_strings.ps1`, `lista.txt`, `result_lista.txt`, `estrutura.txt`): ferramentas de arrumação; apagar ou mover para `legacy/`. Já estão no `.gitignore`.
- **`src/llm/dashboard.py` e `src/inference/v2/predict.py`**: não revisados; mover para `legacy/` ou documentar.
- **Relatórios de fevereiro/2026** em `monitoring/reports/`: da cadeia antiga; os dashboards os ignoram.
- **BankSim e `.pkl`**: o CSV existe em `data/raw/v1`, `data/raw/v2` e `notebooks/` (~50 MB cada); decidir se entra no Git, e se algum `.pkl` precisa de Git LFS.
- **`monitoring/drift_decision.md`**: descreve a v2 stateless de janeiro (com scaler e um drift que não está nos dados); reescrever junto com a decisão sobre os dados da v2.
