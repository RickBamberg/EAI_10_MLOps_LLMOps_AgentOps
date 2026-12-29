## AGENT_CONTEXT.md — 02_Deteccao_Fraudes_MLOps

> **Propósito:** Contexto técnico completo do projeto Detecção de Fraudes, migrado para o padrão EAI_10.
>
> **Última atualização:** Dezembro de 2026  
> **Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
> **Submódulo:** `Projetos/02_Deteccao_Fraudes_MLOps`

---

## 1. Resumo Executivo

**Objetivo:** Detecção de fraude em transações bancárias, utilizando o dataset sintético BankSim (594.643 transações, 7.200 fraudes / 1,21%), com foco em engenharia MLOps: alinhamento treino x produção, monitoramento de drift, dashboards e camada LLM.

**Dataset:** BankSim (`bs140513_032310.csv`), com 10 colunas originais e 180 steps (~6 meses).

### Histórico das versões

| Versão | Localização | Status | Resumo |
|---|---|---|---|
| **v1** | `notebooks/` + `doc/v1/` (visível) e `_legacy/v1/` (código) | Histórico | 24 features agregadas sobre o dataset inteiro (veem o futuro do cliente → **leakage**). Batch-only (`src.inference.v1.predict`), sem API/monitor. ROC-AUC 0,998 inflado. |
| **v2** | `src/models/v2/`, `src/features/v2/`, `src/api/v2/`, `artifacts/model_v2/` | Referência ativa | Corrige leakage: 12 features estáveis com histórico do cliente no treino. API **stateless** (features aproximadas) → desalinhamento treino x API conhecido (PR-AUC 0,877 → 0,760). |
| **v3** | `src/training/train_v3.py`, `src/api/v3/`, `artifacts/model_v3/` | **Produção** | Mesmas 12 features, API **stateful** (`StateManager` + `compute_online_features`, a mesma função do treino) + gatilho LLM (prob ≥ 0,6). |

### Métricas reais do retreino

Dezembro/2026, ambiente `esp_ai`, limiar 0,5, features do treino.

| Versão | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| v2 | 0,9264 | 0,6903 | 0,7911 | 0,9961 | 0,8774 |
| v3 | 0,9166 | 0,6868 | 0,7852 | 0,9962 | 0,8768 |

> **Nota de reprodutibilidade:** v2 reproduziu exatamente os números originais (`sklearn 1.5.2`). v3 variou levemente (original: 0,910 / 0,692 / 0,786 / 0,9965 / 0,8815), porque o retreino rodou em `scikit-learn 1.9.1`. Pequenas diferenças de implementação/split são esperadas.

### Validação da v3

- **Replay (`utils/test_replay_v3.py`):** 20 transações × 12 features **idênticas** entre API e treino; probabilidades idênticas.
- **Tráfego normal:** 20 clientes, 2.714 requisições, 0 erros. Latência mediana de 106 ms, P95 de 160 ms; PSI das features por transação ≤ 0,008.
- **Monitor (`--model v3 --window 1`):** predições estáveis (probabilidade média −19,4%); único alerta crítico em `age` (PSI 0,839), atributo do cliente (esperado com 20 clientes).

### LLM

- Cliente próprio: `src/llm/deepseek_client.py` (não usa `shared/llm_factory`).
- Fila em disco: `llm_queue.json`.
- Worker separado: `llm_worker.py`.
- Gatilho: `prob ≥ 0,6`.
- Chave `DEEPSEEK_API_KEY` no `.env` (raiz do projeto ou raiz do EAI_10).

### Decisão de arquitetura

Projeto **self-contained** — não usa `shared/bootstrap` nem `shared/llm_factory`.

Paths via `Path(__file__).resolve().parents[N]` / `os.path.abspath`.

---

## 2. Estrutura de Arquivos

```text
02_Deteccao_Fraudes_MLOps/
├── AGENT_CONTEXT.md
├── README.md
├── Dockerfile
├── requirements.txt          # API + monitor (o que o Docker instala)
├── requirements-dev.txt      # + treino, dashboards, LLM
├── .dockerignore
├── .gitignore
├── .env                      # DEEPSEEK_API_KEY (não versionado)
├── roadmap.md
│
├── artifacts/
│   ├── model_v2/             # model_v2.pkl, encoders_v2.pkl, reference_features_v2.csv, confusion_matrix.png
│   └── model_v3/             # model_v3.pkl, encoders_v3.pkl, reference_features_v3.csv
│
├── data/
│   ├── raw/v1/, raw/v2/      # BankSim (idênticos — marcador de versão)
│   ├── inference/v1/         # input/output samples
│   └── temp/
│
├── doc/
│   ├── v1/                   # closure.md + model_info.yaml (v1 visível)
│   └── v2/
│       └── desalinhamento_treino_vs_api.json
│
├── monitoring/
│   ├── baseline/             # baseline_v2.json, baseline_v3.json
│   ├── dashboard/            # dashboard_app.py (Streamlit), generate_dashboard.py (HTML)
│   ├── logs/                 # prediction_log.csv (+ arquivados), llm_queue.json, llm_insights.json, processed_llm_ids.txt
│   ├── reports/              # drift_report_*.json (v3) e reports/v2/
│   ├── features_config.py    # FEATURES_ESTAVEIS (12 features)
│   ├── state_manager.py      # Estado do cliente (v2 treino + v3)
│   ├── online_features.py    # compute_online_features
│   ├── monitor.py            # PSI, KS, prediction drift, latência
│   └── drift_decision.md     # decisão sobre drift (reescrito: dados são idênticos; drift via tráfego sintético)
│
├── notebooks/
│   └── fraud_detection_banksim_MLOps.ipynb   # v1 (portfólio)
│
├── src/
│   ├── api/v2/               # main.py, model_loader.py, schemas.py (stateless)
│   ├── api/v3/               # main.py, model_loader.py, schemas.py (stateful + LLM trigger)
│   ├── config/model.yaml
│   ├── data/load_data.py
│   ├── eda/eda_basic.py
│   ├── features/v2/          # build_features.py (treino), build_features_api.py (v2 stateless)
│   ├── llm/                  # deepseek_client.py, llm_queue.py, llm_worker.py
│   ├── models/v2/train.py    # treino v2 + MLflow + baseline + reference
│   └── training/train_v3.py  # treino v3 + MLflow + baseline + reference
│
├── utils/
│   ├── gerar_trafego.py
│   ├── test_replay_v3.py
│   └── experimento_desalinhamento_v2.py
│
├── _legacy/
│   ├── v1/                   # código v1 (models_v1, features_v1, inference_v1, artifacts_model_v1)
│   ├── predict_v2_batch.py
│   ├── llm_dashboard.py
│   ├── psi.py
│   ├── buscar_strings.ps1
│   └── (legacy antigo do projeto)
│
└── mlruns/                   # MLflow local (recriado no retreino)
```

### Mudanças em relação à origem

Origem: `EAI_08_.../01_Deteccao_Fraudes_MLOps/`.

- Renumerado `01_` → `02_`.
- **v1:** código → `_legacy/v1/`; notebook + closure/model_info → visíveis (`notebooks/`, `doc/v1/`).
- Dead code (`predict_v2_batch`, `llm_dashboard`, `psi.py`, `buscar_strings.ps1`) → `_legacy/`.
- `mlruns/` recriado do zero no retreino (paths da máquina anterior removidos).
- MLflow 3.x: `MLFLOW_ALLOW_FILE_STORE=true`, tracking URI absoluto, `name="model"`, `serialization_format="pickle"`.
- Pydantic v2: `src/api/v3/schemas.py` com `ConfigDict` (sem `class Config`).
- `llm_queue.py`: `model_dump()` com fallback.
- `deepseek_client.py` / `llm_worker.py`: paths hardcoded do usuário antigo removidos.
- `api/v3/main.py`: `BASE_DIR` com `os.path.abspath(__file__)`.
- `drift_decision.md` reescrito (dados v2 são idênticos a v1).
- `requirements*` e Dockerfile alinhados ao `esp_ai` (Python 3.11).

---

## 3. Glossário PT/EN

| Termo | Significado |
|---|---|
| `step` | Dia da simulação (0 a 179), não hora |
| `amount` | Valor da transação (R$) |
| `customer`, `merchant`, `category` | IDs do cliente, comerciante e categoria (`es_food`, etc.) |
| `fraud` | Rótulo real (0/1; 1,21% fraude) |
| `FEATURES_ESTAVEIS` | As 12 features do modelo v2/v3 (`monitoring/features_config.py`) |
| `StateManager` | Estado por cliente em memória (`total_tx`, `sum_amount`, `sum_amount_sq`, `last_5_amounts`, `zipcodes`, `merchants`, `step_counts`) |
| `compute_online_features` | Calcula as 12 features a partir da transação + estado (mesma função no treino e na API) |
| `qtd_transacoes` | Transações do cliente no mesmo step antes da atual |
| `alert_freq` | 1 se `qtd_transacoes > 3` |
| `alert_valor` | 1 se `amount > média + 3*desvio` do histórico do cliente |
| `valor_relativo_cliente` | `amount / (média + 1e-6)` (cold start: ~1e6 a 1e9) |
| `amount_media_5steps` | Média dos últimos 5 valores do cliente (ou o próprio valor se não há histórico) |
| `primeira_tx_merchant` | 1 se o cliente nunca comprou nesse merchant |
| `mesma_localizacao` | `zipcodeOri == zipMerchant` (constante no dataset) |
| `num_zipcodes_cliente` | CEPs distintos do cliente |
| PSI | Population Stability Index (drift por feature) |
| KS | Kolmogorov-Smirnov (drift contínuo) |
| `skew` | Desalinhamento treino x API (train-serving skew) |
| `stateful` / `stateless` | API que mantém / não mantém estado do cliente |
| `cold start` | Primeira transação do cliente (sem histórico) |

---

## 4. Padrões

### 4.1 Setup self-contained (não usa `shared/`)

Paths via `Path(__file__)`:

| Arquivo | Resolução |
|---|---|
| `src/api/v2/model_loader.py`, `src/api/v3/model_loader.py` | `Path(__file__).resolve().parents[3]` → raiz |
| `src/models/v2/train.py` | `parents[3]` |
| `src/training/train_v3.py` | `parents[2]` |
| `monitoring/monitor.py` | `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))` |
| `monitoring/dashboard/generate_dashboard.py` | `Path(__file__).resolve().parent.parent.parent` |
| `src/llm/llm_queue.py` | `Path(__file__).parent.parent.parent` |
| `src/llm/llm_worker.py` | `ROOT_DIR = Path(__file__).parent.parent.parent` |
| `src/api/v3/main.py` | `os.path.dirname` ×4 + `os.path.abspath(__file__)` |
| `monitoring/dashboard/dashboard_app.py` | `os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))` |

### 4.2 MLflow 3.x — padrão obrigatório

```python
import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

from pathlib import Path
import mlflow
import mlflow.sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[N]
mlflow.set_tracking_uri(f"file:///{str(PROJECT_ROOT / 'mlruns').replace(os.sep, '/')}")
mlflow.set_experiment("Fraud_Detection_v3_local")

with mlflow.start_run(run_name="rf_v3_online_simulation"):
    ...
    mlflow.sklearn.log_model(model, name="model", serialization_format="pickle")
```

**MLflow UI na CLI:** a variável `MLFLOW_ALLOW_FILE_STORE=true` precisa estar definida na sessão do terminal (`$env:MLFLOW_ALLOW_FILE_STORE = "true"`), porque o CLI é outro processo.

Este projeto não registra o modelo no Model Registry (não usa `registered_model_name`/alias) — só faz tracking das runs. A API carrega de `artifacts/model_vX/` via `joblib.load`.

### 4.3 Pydantic v2

```python
from pydantic import BaseModel, ConfigDict, Field

class Transaction(BaseModel):
    model_config = ConfigDict(json_schema_extra={...})
    # Nunca usar `class Config:` junto com `model_config` (PydanticUserError)
```

### 4.4 APIs

- **v2 (stateless, porta 8001):**

  ```bash
  uvicorn src.api.v2.main:app --port 8001
  ```

- **v3 (stateful, porta 8000):**

  ```bash
  uvicorn src.api.v3.main:app
  ```

**Contrato da API:**

- Obrigatórios: `step`, `amount` (>0), `customer`, `merchant`, `category`.
- Opcionais: `zipcodeOri`, `zipMerchant`, `gender`, `age`.

**Resposta:**

```json
{
  "request_id": "...",
  "fraud_probability": 0.0,
  "fraud_prediction": 0,
  "model_version": "...",
  "latency_ms": 0.0
}
```

- Threshold de predição: 0,5 (hardcoded).
- Gatilho LLM (v3): `prob ≥ 0,6` → `enqueue_for_llm(...)` (não bloqueia a API).

### 4.5 Monitoramento

Comando:

```bash
python -m monitoring.monitor --model v3 --window 1
```

Também pode ser executado com `--model v2`.

Compara `prediction_log.csv`, filtrado por `model_version`, com:

- `artifacts/model_vX/reference_features_vX.csv` (50 mil linhas do treino) → PSI + KS.
- `monitoring/baseline/baseline_vX.json` → prediction drift.

**Limites:**

| Indicador | Atenção | Crítico |
|---|---:|---:|
| PSI | 0,10 | 0,25 |
| Variação da probabilidade média | 20% | 50% |
| Latência mediana | > 500 ms | — |
| Latência P95 | > 1000 ms | — |

- `AMOSTRA_RECOMENDADA = 1000`: abaixo disso, variação > 50% vira `"ATENÇÃO (amostra pequena)"`.
- `ATRIBUTOS_CLIENTE = {"age", "gender_encoded"}`: PSI oscila com poucos clientes (documentado no console e no HTML).

### 4.6 Dashboards

**HTML estático:**

```bash
python -m monitoring.dashboard.generate_dashboard --model v3
```

Gera `monitoring/reports/dashboard_v3.html`.

Rebaixa para ATENÇÃO quando o crítico está só em `age`/`gender_encoded`.

**Streamlit:**

```bash
streamlit run monitoring/dashboard/dashboard_app.py
```

Possui 6 abas:

1. Data drift
2. Predições
3. Distribuições
4. Operacional
5. Histórico
6. Insights LLM

### 4.7 LLM (v3)

**Fila:** `monitoring/logs/llm_queue.json`

Estrutura:

```json
[
  {
    "request_id": "...",
    "timestamp": "...",
    "fraud_probability": 0.0,
    "transaction": {},
    "processed": false
  }
]
```

**Worker:**

```bash
python src/llm/llm_worker.py
```

- Executar em terminal separado.
- Ciclo de 3 segundos.
- Deduplicação por `processed_llm_ids.txt`.

**Insights:** `monitoring/logs/llm_insights.json`

Estrutura:

```json
[
  {
    "request_id": "...",
    "generated_at": "...",
    "fraud_probability": 0.0,
    "insight": "...",
    "transaction": {},
    "model_features": {},
    "llm_used": true,
    "success": true,
    "tokens_used": 0
  }
]
```

- O worker lê as 7 features de contexto do `prediction_log.csv` pelo `request_id` (`FEATURES_CONTEXTO`).
- Prompt:
  - Valor em múltiplos da mediana do treino (`MEDIANA_VALOR_TREINO = 27.0`).
  - `step` como dia (0–179).
  - Cold start detectado por `valor_relativo_cliente > 1e5`.
  - Proíbe inventar dispositivo/IP/horário.
  - `max_tokens=350`, `temperature=0.2`.

**Custo:** ~US$ 0,00007 por insight.

### 4.8 Documentação

- `AGENT_CONTEXT.md`: 10 seções.
- `README.md`: 7 seções.
- Rodapé com Versão / Módulo pai / Submódulo / Última atualização.

---

## 5. Notebooks

| Arquivo | Status | Conteúdo |
|---|---|---|
| `notebooks/fraud_detection_banksim_MLOps.ipynb` | 📦 Histórico (v1) | EDA, 24 features agregadas (com leakage), LR/RF/GB, métricas offline. Visível como registro da fase 0. Os imports antigos (`from features.v1...`) não rodam mais (código v1 está em `_legacy/v1/`). |
| `_legacy/v1/notebooks/relatorio_para_auditoria.ipynb` | 📦 Legado | Modelo alternativo com split temporal e anti-leakage (14 features, RF 100/20); gera Excel + PNG de auditoria. Não alimenta v2/v3 nem a API. |

**Métricas do v1 (histórico, com leakage):**

- ROC-AUC ~0,998
- Precision ~0,725
- Recall ~0,875
- F1 ~0,793

Esses números não são comparáveis com v2/v3 em produção (ver seção 1).

**Métricas do retreino (v2/v3):** ver seção 1.

---

## 6. Erros Comuns / Armadilhas

### 6.1 MLflow 3.13+ — file store em manutenção

**Sintoma:** `MlflowException: ... maintenance mode` (no treino ou no MLflow UI).

**Correção:**

No script:

```python
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
```

No terminal, antes do MLflow UI:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
```

### 6.2 MLflow 3.x — skops recusa `sklearn.tree._tree.Tree`

**Sintoma:** `UntrustedTypesFoundException: ['sklearn.tree._tree.Tree']` no `log_model` (RandomForest/DecisionTree/GB).

**Correção:**

```python
mlflow.sklearn.log_model(
    model,
    name="model",
    serialization_format="pickle"
)
```

Alternativa: `skops_trusted_types=["sklearn.tree._tree.Tree"]`.

O warning de pickle do MLflow é esperado, não é erro.

### 6.3 MLflow 3.x — `artifact_path` deprecated

**Correção:** usar `name="model"`.

### 6.4 `mlruns/` com `artifact_location` de outra máquina

**Sintoma:**

```text
PermissionError: [WinError 5] Access is denied: 'C:\Users\<OutroUsuario>'
```

**Correção:**

- Apagar `mlruns/` e recriar no retreino.
- Configurar tracking URI absoluto.

Este projeto não usa os experiments antigos `Fraud_Detection_v2` / `_Monitoring`.

### 6.5 Pydantic v2 — `"Config" and "model_config" cannot be used together`

**Sintoma:** `PydanticUserError: config-both` no import do `schemas.py`.

**Correção:** remover `class Config:` e usar somente:

```python
model_config = ConfigDict(json_schema_extra=...)
```

Aplicado em `src/api/v3/schemas.py`.

### 6.6 `llm_queue.py` — `.dict()` deprecated

**Correção:** usar `model_dump()` com fallback para `.dict()`.

### 6.7 Paths hardcoded do usuário antigo (`C:/Users/pcwin/...`)

O problema ocorria em `deepseek_client.py` e `llm_worker.py`, inclusive na mensagem de erro do `ValueError`.

**Correção:**

- Usar `.env` na raiz do projeto (`02_.../.env`) ou na raiz do EAI_10.
- Utilizar `load_dotenv(..., override=True)`.

### 6.8 `test_replay_v3` / `gerar_trafego` — `ConnectionRefusedError` (porta 8000)

A API não estava no ar.

**Correção:** manter `uvicorn src.api.v3.main:app` rodando em outro terminal.

No Windows, não clicar na janela do uvicorn durante o envio, pois o QuickEdit pausa o processo.

### 6.9 pyarrow — DLL load failed no Windows (Streamlit)

**Sintoma:** `ImportError: DLL load failed while importing lib` ao rodar Streamlit.

**Causa:** instalação mista de `pyarrow` via pip e conda-forge:

- `pyarrow 26.0.1 pypi_0`
- `pyarrow-core 23.0.1 conda-forge`

O `vc_redist.x64.exe` já estava instalado (`0x80070666`).

**Correção:** remover tudo e reinstalar somente via conda-forge.

```powershell
pip uninstall -y pyarrow pyarrow-hotfix

conda remove -n esp_ai --force pyarrow pyarrow-core

# Apagar também:
# site-packages\pyarrow*
# conda-meta\pyarrow*.json

conda clean --all -y
pip cache purge

conda install -n esp_ai -c conda-forge --strict-channel-priority pyarrow
```

A instalação resultou na versão 23.0.1, compatível com NumPy 1.26.4.

### 6.10 Cold start

Na primeira transação do cliente:

- `valor_relativo_cliente` fica entre ~1e6 e 1e9.
- `alert_valor = 1`.

O comportamento é consistente entre treino/API, mas distorce o baseline e gera `fraud_probability` alta artificialmente.

Tratar exige retreinar.

### 6.11 `age` / `gender_encoded` — PSI instável com poucos clientes

São atributos do cliente, não da transação.

Com 20 clientes, o PSI pode dar crítico mesmo em tráfego normal.

O monitor avisa no console; o `generate_dashboard.py` rebaixa o selo para ATENÇÃO quando o crítico está somente nesses dois atributos (`ATRIBUTOS_CLIENTE`).

### 6.12 `data/raw/v2` é idêntico a `data/raw/v1`

Mesmo hash. Mantido como marcador de versão (decisão de 07/10/2026).

O drift não está nos dados — é demonstrado com `gerar_trafego --cenario drift`.

`monitoring/drift_decision.md` foi reescrito.

### 6.13 `mesma_localizacao` constante no dataset

CEPs únicos → a feature é constante; o monitor a ignora (`tipo = constante`).

### 6.14 Métricas do `gerar_trafego` são otimistas

Parte das linhas foi usada no treino.

As métricas servem para comparar versões no mesmo lote, não como métrica de generalização.

Com `--cenario drift`, os valores são alterados, mas o rótulo é o original — ler com cautela.

### 6.15 v2 stateless — desalinhamento treino x API

Medido em `doc/v2/desalinhamento_treino_vs_api.json`:

| Indicador | Treino | API |
|---|---:|---:|
| PR-AUC | 0,877 | 0,760 |
| Precision | 0,926 | 0,780 |

FPs aproximadamente 3,4 vezes maiores.

O monitor da v2 acusa PSI 12 em `qtd_transacoes` e 10,7 em `primeira_tx_merchant`, mesmo em tráfego normal.

É o problema que a v3 corrige.

### 6.16 Duas APIs na mesma porta → erro 10048

- v3 = 8000 (padrão).
- v2 = 8001 (`--port 8001`).

### 6.17 Container grava timestamp em UTC

A API local grava em horário local.

Passar `-e TZ=America/Bahia` no `docker run` (a imagem inclui tzdata) ou manter API e monitor do mesmo lado.

### 6.18 `llm_worker.py` — item que falha por erro de API é marcado como processado

Falha da API vira insight com `success=false` e não é reprocessado.

Limitação conhecida, documentada nos próximos passos.

### 6.19 Dashboards antigos movidos para `_legacy/`

- `streamlit_app.py`, `visualize_drift.py`, `dashboard_enhanced.py` (leem `baseline_stats.json` da cadeia antiga) → `_legacy/dashboards/`.
- `src/llm/dashboard.py` (não revisado, Plotly ausente) → `_legacy/`.
- `monitoring/psi.py` (não importado; monitor tem PSI próprio) → `_legacy/`.

---

## 7. O que não está aqui

- `data/raw/*.csv` (BankSim, 594.643 linhas) — pesado; não reproduzido neste documento.
- Artefatos binários (`*.pkl`, `reference_features_*.csv`, `confusion_matrix.png`) — gerados pelo retreino.
- `mlruns/` — recriado no retreino (o antigo tinha paths de outra máquina).
- Logs e relatórios gerados (`monitoring/logs/*`, `monitoring/reports/*`) — saída de runtime.
- Código v1 — está em `_legacy/v1/` e `doc/v1/` (`closure/model_info`).
- Notebook alternativo de auditoria — `_legacy/v1/notebooks/relatorio_para_auditoria.ipynb`.
- `shared/bootstrap` — não usado (projeto self-contained).

---

## 8. Conexões com outros módulos

| Módulo | Conexão |
|---|---|
| `EAI_10_MLOps_LLMOps_AgentOps/01_Fundamentos_MLOps` | Conceitos de pipeline, MLflow, registry |
| `EAI_10_MLOps_LLMOps_AgentOps/02_ML_Production` | Padrões FastAPI + Pydantic v2 (aqui com API stateful) |
| `EAI_10_MLOps_LLMOps_AgentOps/03_Monitoramento_ML` | PSI, KS, prediction drift, latência, dashboards — este projeto é a aplicação prática |
| `EAI_10_MLOps_LLMOps_AgentOps/04_LLMOps` | Fila + worker + DeepSeek (camada LLM) |
| `EAI_10_MLOps_LLMOps_AgentOps/07_FinOps_e_Custos` | Custo por insight (~US$ 0,00007) |
| `Projetos/01_Diabetes_MLOps` | Mesmo padrão MLflow 3.x + Pydantic v2 (retreino, pickle, `MLFLOW_ALLOW_FILE_STORE`) |
| `Projetos/03_Sistema_Recomendacao_MLOps` | Próximo projeto da migração |
| `shared/bootstrap.py` | Não usado |

---

## 9. FAQ

### 1. Por que a API v3 carrega de `artifacts/` e não do MLflow Registry?

O projeto nunca registrou modelos no Registry (só tracking de runs).

A API usa `joblib.load` em `artifacts/model_vX/`, com validação de `n_features_in_` e `feature_names_in_` contra `FEATURES_ESTAVEIS` (falha explícita se divergir).

### 2. Por que v3 e não v2 em produção?

A v2 usa API stateless com features aproximadas (desalinhamento medido: PR-AUC 0,877 → 0,760).

A v3 usa `StateManager` + `compute_online_features`, a mesma função do treino, comprovado pelo replay.

A v2 fica na porta 8001 como referência do problema.

### 3. O que é o replay (`test_replay_v3`)?

Pega 20 transações de um cliente em ordem de step, calcula as features esperadas pela lógica do treino, envia para a API, lê o `prediction_log.csv` pelos `request_id` e compara as 12 features e a probabilidade.

Resultado validado: idênticas.

### 4. Por que `age` deu alerta crítico de PSI no tráfego normal?

`age` é atributo do cliente.

Com 20 clientes na janela, a distribuição de idades não reproduz a referência (50 mil linhas).

As features da transação ficaram com PSI ≤ 0,008.

O monitor avisa; o dashboard HTML rebaixa para ATENÇÃO.

### 5. Por que pyarrow falhou e como resolveu?

Havia `pyarrow` do pip (26.0.1) + `pyarrow-core` do conda-forge (23.0.1), causando conflito de DLL.

Limpeza total + instalação via conda-forge resolveu:

```bash
conda install -n esp_ai -c conda-forge --strict-channel-priority pyarrow
```

Versão instalada: 23.0.1, compatível com NumPy 1.26.4.

### 6. Por que o v2 `log_model` deu `UntrustedTypesFoundException`?

MLflow 3.x usa skops por padrão; `sklearn.tree._tree.Tree` (RandomForest) não é confiável por padrão.

Correção: `serialization_format="pickle"`.

### 7. Por que `mlflow ui` reclamou de maintenance mode mesmo com o treino funcionando?

A variável `MLFLOW_ALLOW_FILE_STORE=true` estava somente dentro dos scripts.

O CLI é outro processo — precisa ser definida no terminal:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
```

### 8. Os números do retreino mudaram em relação aos documentos antigos?

- v2: idênticos.
- v3: levemente diferentes (`sklearn 1.5.2` → `1.9.1`).

Está documentado na seção 1. Os números novos são os válidos.

### 9. Onde está a v1?

- Código em `_legacy/v1/`.
- Notebook visível em `notebooks/`.
- Documentação em `doc/v1/` (opção D: histórico visível, código isolado).

A v1 tem leakage (24 features agregadas sobre o dataset inteiro) e não roda na API.

### 10. Por que `data/raw/v2` é igual a `data/raw/v1`?

Decisão de 07/10/2026: mesmo hash; mantido como marcador de versão.

O drift é demonstrado com `gerar_trafego --cenario drift` (amount × 2.5, 20% categoria `es_travel`).

### 11. Como demonstrar drift no monitor?

```bash
python -m utils.gerar_trafego --model v3 --clientes 20 --cenario drift

python -m monitoring.monitor --model v3 --window 1
```

Resultado esperado:

- `amount` PSI ~0,33.
- `amount_media_5steps` PSI ~0,72.
- `category_encoded` PSI ~0,49.
- Probabilidade média +171%.

### 12. Como rodar o LLM?

Configurar `DEEPSEEK_API_KEY` no `.env` (raiz do projeto ou do EAI_10).

Em terminal separado:

```bash
python src/llm/llm_worker.py
```

Gatilho: probabilidade ≥ 0,6 na API v3.

### 13. O `prediction_log.csv` é compartilhado entre v2 e v3?

Sim, com coluna `model_version`.

O monitor filtra por versão (`--model`).

O `gerar_trafego` arquiva o log antes de cada lote (`prediction_log_YYYYMMDD_HHMMSS.csv`). Manter os arquivados em `monitoring/logs/`, pois o dashboard liga insights do LLM à versão lendo `prediction_log*.csv`.

### 14. Como recriar o ambiente do zero?

```bash
conda activate esp_ai

pip install -r requirements-dev.txt

python -m src.models.v2.train

python -m src.training.train_v3
```

O `requirements.txt` é o mínimo para API + monitor + Docker.

### 15. Posso apagar `_legacy/`?

Sim, se não precisar do histórico v1 nem dos utilitários antigos.

O fluxo v2/v3/API/monitor não importa nada de `_legacy/`.

O `doc/v1/` e o notebook v1 visível são independentes.

---

## 10. Tags de Busca

`#mlops` `#fraud-detection` `#banksim` `#mlflow-3` `#pydantic-v2` `#fastapi` `#stateful-api` `#train-serving-skew` `#v1` `#v2` `#v3` `#drift-detection` `#psi` `#ks-test` `#streamlit` `#llm` `#deepseek` `#llm-worker` `#finops` `#self-contained` `#migracao-eai10` `#serialization-pickle` `#file-store` `#cold-start` `#pyarrow-conda` `#sklearn-1-9`

---

**Versão:** 2.0 (padrão EAI_10)  
**Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
**Submódulo:** `Projetos/02_Deteccao_Fraudes_MLOps`  
**Última atualização:** Dezembro de 2026

---