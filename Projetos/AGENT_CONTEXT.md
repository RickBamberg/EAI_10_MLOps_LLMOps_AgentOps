# 📚 AGENT_CONTEXT.md — Projetos (EAI_10)

> **Propósito:** Visão agregada dos 4 projetos MLOps/LLMOps migrados para o EAI_10. Para detalhes, consultar o `AGENT_CONTEXT.md` de cada projeto.
>
> **Última atualização:** Dezembro 2026  
> **Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
> **Submódulo:** `Projetos`

---

## 1. Resumo Executivo

**O que é esta pasta:** os 4 projetos práticos do EAI_10 — cada um com código, documentação (`AGENT_CONTEXT.md` com 10 seções + `README.md` com 7 seções) e artefatos próprios. A documentação detalhada de cada projeto fica dentro da própria pasta.

### Tabela comparativa

| # | Projeto | Problema | Dataset | Modelo ativo | Métrica principal | MLflow | LLM | `shared/` |
|---|---|---|---|---|---|---|---|---|
| 01 | Diabetes_MLOps | Classificação binária | Pima Indians (768) | RF (200/10) | ROC-AUC 0.8311 | File store + Registry | — | Não |
| 02 | Deteccao_Fraudes_MLOps | Classificação binária | BankSim (594.643) | RF v3 (200/10) | PR-AUC 0.8768 | File store | Own (queue+worker) | Não |
| 03 | Sistema_Recomendacao_MLOps | Recomendação | DBVendas (18.400/212) | Híbrido CF+TF-IDF | Coverage 83,0% (v2) | SQLite (`data/mlflow.db`) | `shared/llm_factory` | Sim (bootstrap+factory) |
| 04 | Assistente_Tecnico_IA | RAG sobre docs | 2.502 chunks (EAI_00..EAI_10) | v3 LangChain/LCEL | — | — | Own (OpenAI SDK/ChatOpenAI) | Sim (bootstrap+tool_runner) |

### Progressão: MLOps → LLMOps

1. **01 Diabetes** — pipeline clássico (treino → MLflow + registry → API FastAPI).
2. **02 Fraudes** — múltiplas versões (v1/v2/v3), train-serving skew medido, monitoring de drift (PSI/KS), camada LLM assíncrona (fila + worker).
3. **03 Recomendação** — CF + content-based + pós-processamento + LLM; MLflow em SQLite; API agregadora.
4. **04 Assistente Técnico** — RAG sobre os `AGENT_CONTEXT.md` do curso; Flask + FastAPI; 3 backends (FAISS/ChromaDB/LangChain).

### Decisões arquiteturais transversais

- Todos usam **Pydantic v2**.
- Todos têm **FastAPI** (01/02/03 como servidor principal; 04 combina Flask + FastAPI).
- Documentação com **10/7 seções** em cada projeto.
- `shared/` (bootstrap, llm_factory, tool_runner) é usado por **03 e 04**; **01 e 02 são self-contained**.
- MLflow:
  - **01/02:** file store (`mlruns/`) com `MLFLOW_ALLOW_FILE_STORE=true`.
  - **03:** SQLite (`data/mlflow.db`).
  - **04:** não usa.

---

## 2. Estrutura de Arquivos

```text
Projetos/
├── AGENT_CONTEXT.md              # este arquivo (10 seções)
├── README.md                     # pitch + tabela + próximos passos (7 seções)
│
├── 01_Diabetes_MLOps/
│   ├── AGENT_CONTEXT.md + README.md
│   ├── src/ (models, features, api, inference)
│   ├── artifacts/model_v1/
│   ├── data/raw/v1/
│   ├── mlruns/
│   ├── app.py (Flask UI)
│   └── Dockerfile
│
├── 02_Deteccao_Fraudes_MLOps/
│   ├── AGENT_CONTEXT.md + README.md
│   ├── src/ (models/v2, training, api/{v2,v3}, llm, features/v2, data, eda, config)
│   ├── monitoring/ (monitor, online_features, state_manager, baseline, dashboard, logs, reports)
│   ├── artifacts/model_{v2,v3}/
│   ├── data/raw/{v1,v2}/
│   ├── utils/ (gerar_trafego, test_replay_v3, experimento_desalinhamento_v2)
│   ├── mlruns/
│   ├── notebooks/ + doc/v1/
│   ├── _legacy/ (v1_code, predict_v2_batch, llm_dashboard, psi, ...)
│   └── Dockerfile
│
├── 03_Sistema_Recomendacao_MLOps/
│   ├── AGENT_CONTEXT.md + README.md
│   ├── api/ (app.py agregador + v1/v2/v3 routers + main_api)
│   ├── core/ (data_loader, schemas)
│   ├── models/ (v1_popularity, v2_collaborative, v3_hybrid)
│   ├── llm/ (deepseek_client wrapper sobre shared/llm_factory, explainer)
│   ├── mlflow_tracking/train.py
│   ├── monitoring/drift.py
│   ├── dashboard/app.py
│   ├── data/ (DBVendas.db read-only, mlflow.db)
│   ├── notebooks/ (01..03 diagnósticos .py)
│   ├── scripts/comparar_versoes.py
│   └── docker/Dockerfile
│
└── 04_Assistente_Tecnico_IA/
    ├── AGENT_CONTEXT.md + README.md
    ├── app.py (Flask 5000) + api.py (FastAPI 8000)
    ├── v1/ (FAISS) · v2/ (ChromaDB) · v3/ (LangChain/LCEL)
    ├── templates/index.html
    ├── docs/ (arquitetura, evolucao, mlops)
    ├── Dockerfile + docker-compose.yml
    ├── test/ (teste_dsml, teste_manual, teste_rapido)
    └── ...
```

### Dados fora de `Projetos/`

Dados centralizados pelo `shared/bootstrap` no projeto 04 e banco `DBVendas` no projeto 03:

| Localização | Utilização |
|---|---|
| `Especialista_em_AI_New/data/chroma_db/` | 04 — 2.502 chunks |
| `Especialista_em_AI_New/data/cache/indice_rag.pkl` | 04 — FAISS v1 |
| `Especialista_em_AI_New/data/historico/` | 04 — histórico v1/v2/v3 |
| `DBVendas.db` | 03 — read-only, local do 03; compartilhado com o agente de vendas |

---

## 3. Glossário PT/EN

| Termo | Significado |
|---|---|
| MLOps | Disciplina de levar ML para produção (treino, deploy, monitoramento) |
| LLMOps | MLOps aplicado a LLMs (prompts, RAG, custos, evals) |
| AgentOps | Operação de agentes (tool calling, observabilidade, segurança) |
| MLflow | Tracking/registry de runs e modelos |
| MLFLOW_ALLOW_FILE_STORE | Opt-out do bloqueio do file store (MLflow 3.13+) |
| Registry | Catálogo de modelos versionados (01: Diabetes_RF + alias production) |
| Alias | Nome lógico para uma versão registrada (production, staging) |
| Train-serving skew | Desalinhamento entre features do treino e da API (02 v2) |
| Cold-start | Cliente sem histórico (02 v2/v3, 03 v2/v3) |
| Data leakage | Features que "veem o futuro" (01, 02 v1) |
| Drift | Mudança na distribuição dos dados/predições ao longo do tempo |
| PSI | Population Stability Index (drift por feature/categoria) |
| KS | Kolmogorov-Smirnov (drift contínuo) |
| RAG | Retrieval-Augmented Generation (04) |
| Chunk | Pedaço de documento indexado (04) |
| Embedding | Vetor numérico de texto (04) |
| LCEL | LangChain Expression Language (04 v3) |
| `shared/` | Pacote central do EAI_10 (bootstrap, llm_factory, tool_runner) |

---

## 4. Padrões (transversais aos 4 projetos)

### 4.1 Self-contained vs híbrido (`shared/`)

| Projeto | Estratégia | Como resolve paths | Por quê |
|---|---|---|---|
| 01 Diabetes | Self-contained | `Path(__file__).resolve().parents[N]` | Projeto simples, sem LLM |
| 02 Fraudes | Self-contained | `Path(__file__).resolve().parents[N]` | LLM próprio (queue+worker) |
| 03 Recomendação | Híbrido | `Path(__file__)` para dados locais + `shared/bootstrap` para llm_factory | Explicações via `shared/llm_factory.chat()` |
| 04 Assistente | Híbrido | `shared/bootstrap` (`bs.get_*`) | Índices/histórico centralizados; `shared/tool_runner` importado (compat; fluxo é RAG direto) |

**Regra prática:** use `shared/` quando precisar de `llm_factory` ou de dados centralizados; caso contrário, self-contained é mais simples de deploy.

### 4.2 MLflow

| Projeto | Backend | Env var | Registry |
|---|---|---|---|
| 01 | File store (`mlruns/`) | `MLFLOW_ALLOW_FILE_STORE=true` | Sim (`Diabetes_RF` + alias `production`) |
| 02 | File store (`mlruns/`) | `MLFLOW_ALLOW_FILE_STORE=true` | Não (só tracking) |
| 03 | SQLite (`data/mlflow.db`) | — | Não |
| 04 | — | — | — |

**MLflow UI:**

Projetos 01 e 02:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
mlflow ui --backend-store-uri ./mlruns
```

Projeto 03:

```powershell
mlflow ui --backend-store-uri "sqlite:///data/mlflow.db"
```

### 4.3 Pydantic v2 (todos)

| v1 (quebra) | v2 (correto) |
|---|---|
| `.dict()` | `.model_dump()` |
| `class Config: allow_population_by_field_name` | `model_config = ConfigDict(populate_by_name=True)` |
| `class Config: json_schema_extra` | `model_config = ConfigDict(json_schema_extra=...)` |
| `Field(..., alias="X")` | Continua igual |

### 4.4 Camada LLM

| Projeto | Provider | Estratégia | Chamada |
|---|---|---|---|
| 01 | — | — | — |
| 02 | DeepSeek | Fila em disco + worker separado | Assíncrona (não bloqueia a API) |
| 03 | DeepSeek | `shared/llm_factory.chat()` | Síncrona + `ThreadPoolExecutor(5)` + fallback por regra |
| 04 | DeepSeek | OpenAI SDK (v1/v2) ou ChatOpenAI (v3) | Síncrona (por pergunta) |

### 4.5 Docker / build context

| Projeto | Contexto | Notas |
|---|---|---|
| 01 | Projeto | `ARG APP_TYPE=fastapi\|flask`; `python:3.11-slim` |
| 02 | Projeto | `python:3.11-slim`; volumes para logs/reports |
| 03 | Raiz do EAI_10 | Copia `shared/` + `Projetos/03_.../` |
| 04 | Raiz do EAI_10 | Copia `shared/` + `Projetos/04_.../`; profiles flask/fastapi |

### 4.6 Monitoramento (PSI/KS)

- **02:** `monitoring/monitor.py` — PSI contínuo/discreto + KS + prediction drift + latência; `age`/`gender_encoded` (atributos do cliente) recebem aviso (oscilam com poucos clientes); `AMOSTRA_RECOMENDADA=1000`.
- **03:** `monitoring/drift.py` — PSI sobre categorias recomendadas; PSI = 0,0005.
- **01 e 04:** não monitoram drift.

**Thresholds (02/03):**

| PSI | Classificação |
|---|---|
| Menor que 0,10 | OK |
| 0,10–0,25 | Atenção |
| Maior que 0,25 | Crítico |

### 4.7 Versionamento v1 → v2 → v3

- **02:** v1 leakage (legacy); v2 stateless com skew (referência); v3 stateful (produção).
- **03:** v1 popularidade (fallback); v2 ALS (referência); v3 híbrido + LLM (produção).
- **04:** v1 FAISS; v2 ChromaDB; v3 LangChain/LCEL (produção).
- **01:** só v1 ativo (`Diabetes_ant.ipynb` está em `_legacy/`).

### 4.8 Documentação

Todos os projetos têm:

- `AGENT_CONTEXT.md` (10 seções).
- `README.md` (7 seções).

Ambos seguem o padrão EAI_10, com rodapé contendo:

- Versão
- Módulo pai
- Submódulo
- Última atualização

---

## 5. Projetos (índice)

### 5.1 01_Diabetes_MLOps

**Dataset:** Pima Indians (768 pacientes, 8 features).

**Modelo:** RandomForest (`n_estimators=200`, `max_depth=10`, `random_state=42`).

**Métricas** (limiar 0,5, split 70/30):

| Métrica | Resultado |
|---|---:|
| Accuracy | 0.7489 |
| Precision | 0.6825 |
| Recall | 0.5309 |
| F1 | 0.5972 |
| ROC-AUC | 0.8311 |

**API:** `FastAPI src.api.main:app` (porta 8000), threshold 0.3, Pydantic v2.

**MLflow:** file store (`mlruns/`) + registry `Diabetes_RF` + alias `production`.

**Validação:**
- Treino reprodutível.
- API 200 nos 2 formatos (PT/EN).
- Swagger.
- Alias confirmado.

**Documentação:**
- `01_Diabetes_MLOps/AGENT_CONTEXT.md`
- `01_Diabetes_MLOps/README.md`

### 5.2 02_Deteccao_Fraudes_MLOps

**Dataset:** BankSim (594.643 transações, 7.200 fraudes / 1,21%).

**Modelo v3 (produção):** RandomForest (`n_estimators=200`, `max_depth=10`), 12 features estáveis (`FEATURES_ESTAVEIS`).

**Modelo v2 (referência):** RF `max_depth=15`, `min_samples_leaf=5`.

**Métricas** (retreino, limiar 0,5):

| Versão | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| v2 | 0.9264 | 0.6903 | 0.7911 | 0.9961 | 0.8774 |
| v3 | 0.9166 | 0.6868 | 0.7852 | 0.9962 | 0.8768 |

**Desalinhamento v2 (features stateless):**

- PR-AUC: 0.877 → 0.760.
- FPs: aproximadamente 3,4×.
- Referência: `doc/v2/desalinhamento_treino_vs_api.json`.

**API v3:** `src.api.v3.main:app` (porta 8000) — stateful (`StateManager`), threshold 0.5, gatilho LLM ≥ 0.6.

**API v2:** `src.api.v2.main:app --port 8001` (stateless — referência do skew).

**MLflow:** file store (`mlruns/`), experiments:

- `Fraud_Detection_v2_local`
- `Fraud_Detection_v3_local`

**LLM:** `src/llm/deepseek_client.py` próprio; fila em disco (`llm_queue.json`) + worker (`llm_worker.py`).

**Monitoramento:**
- `monitoring/monitor.py`
- `generate_dashboard.py` (HTML)
- `dashboard_app.py` (Streamlit)

**Validação:**
- Retreino v2/v3.
- Replay 20×12 idênticas.
- Tráfego: 2.714 requisições / 0 erros.
- Latência mediana: 106 ms.
- P95: 160 ms.
- Monitor PSI ≤ 0,008 nas features de transação.
- `age`: PSI 0,839 — atributo do cliente, documentado.

**Documentação:**
- `02_Deteccao_Fraudes_MLOps/AGENT_CONTEXT.md`
- `02_Deteccao_Fraudes_MLOps/README.md`

### 5.3 03_Sistema_Recomendacao_MLOps

**Dataset:** `DBVendas.db` (18.400 clientes, 212 produtos, 100.000 transações; read-only).

**Modelos:**
- v1: Popularidade.
- v2: ALS (`implicit`).
- v3: Híbrido CF + TF-IDF + pós-processamento + LLM.

**Métricas** (retreino):

| Versão | P@5 | R@5 | Coverage |
|---|---:|---:|---:|
| v1 | 0.0053 | 0.0265 | 2,4% |
| v2 | 0.0046 | 0.0229 | 83,0% |

**API:**

- Agregador: `api.app:app` (porta 8000).
- Rotas:
  - `/v1/recomendar`
  - `/v2/recomendar`
  - `/v3/recomendar`
  - `/health`
  - `/model-info`
- Standalones: `api.vN.main_api:app` (8001/8002/8003).

**MLflow:** SQLite (`data/mlflow.db`), experiment `Recomendacao_MLOps` (runs `v1_popularidade`, `v2_als`).

**LLM:**

- `llm/deepseek_client.py` = wrapper sobre `shared.llm_factory.chat()`.
- `ThreadPoolExecutor(5)` + fallback por regra.
- Pós-processamento v3: filtro, dedupe, `MAX_POR_CATEGORIA=2`, fallback popularidade.

**Monitoramento:** `monitoring/drift.py` (PSI categorias; 0,0005).

**Dashboard:** `dashboard/app.py` (Streamlit).

**Validação:**
- Retreino v1/v2.
- API 200.
- v3 com explicações DeepSeek.
- `comparar_versoes` v1/v2/v3: 49,3 / 32,5 / 1466,9 ms.
- Drift PSI 0,0005.

**Documentação:**
- `03_Sistema_Recomendacao_MLOps/AGENT_CONTEXT.md`
- `03_Sistema_Recomendacao_MLOps/README.md`

### 5.4 04_Assistente_Tecnico_IA

**Corpus:** `AGENT_CONTEXT.md` de EAI_00..EAI_10 → 2.502 chunks (reindexado dez/2026; original 1.553 FAISS / 1.763 ChromaDB).

**Backends:**
- v1: FAISS + pkl.
- v2: ChromaDB puro.
- v3: LangChain 1.x / LCEL.

**Servidores:**
- `app.py` (Flask 5000, HTML).
- `api.py` (FastAPI 8000, REST + Swagger).

**Rotas:**
- `POST /chat`
- `POST /limpar`
- `GET /status`
- FastAPI: `/docs`, `/redoc`.

**Memória:**
- `historico_global` por versão (20 mensagens).
- `_precisa_rag()` evita RAG em perguntas gerais.
- Query expansion (v2/v3).

**LLM:** OpenAI SDK (v1/v2) ou ChatOpenAI (v3, LCEL); DeepSeek.

**Validação:**
- v1/v2/v3 em Flask e FastAPI.
- 5 fontes.
- Arquivo preenchido em v2/v3 (v1: `""`).
- Histórico + timestamp.
- `/status` reporta chunks.

**Documentação:**
- `04_Assistente_Tecnico_IA/AGENT_CONTEXT.md`
- `04_Assistente_Tecnico_IA/README.md`

---

## 6. Erros Comuns / Armadilhas (transversais)

### 6.1 GPU GeForce 930M (sm_50)

**Sintoma:** `AcceleratorError: no kernel image` (PyTorch CUDA).

**Fix:**

```python
SentenceTransformer(..., device='cpu')
```

Ou no PowerShell:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
```

**Afeta:** 02 e 04.

### 6.2 MLFLOW_ALLOW_FILE_STORE=true (MLflow 3.13+)

**Sintoma:** `MlflowException: maintenance mode`.

**Fix:**

No script:

```python
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
```

No terminal:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
```

**Afeta:** 01 e 02.

### 6.3 `mlruns/` com paths de outra máquina

**Sintoma:** `PermissionError: ... 'C:\Users\<OutroUsuario>'`.

**Fix:** apagar `mlruns/` e recriar; usar tracking URI absoluto.

**Afeta:** 01 e 02.

### 6.4 MLflow 3.x — `artifact_path` → `name=`

**Sintoma:** deprecation warning/erro.

**Fix:**

```python
mlflow.sklearn.log_model(pipeline, name="model", ...)
```

**Afeta:** 01 e 02.

### 6.5 MLflow 3.x — skops recusa `sklearn.tree._tree.Tree`

**Sintoma:** `UntrustedTypesFoundException: ['sklearn.tree._tree.Tree']`.

**Fix:**

```python
serialization_format="pickle"
```

**Afeta:** 01 e 02.

### 6.6 MLflow 3.x — stages removidos

**Sintoma:** `transition_model_version_stage` não existe.

**Fix:** usar alias via:

```python
client.set_registered_model_alias(name, alias, version)
```

**Afeta:** 01 (registry).

### 6.7 `mlflow ui` sem `--backend-store-uri` cria banco vazio na raiz

**Sintoma:** UI só mostra Default; aparece `mlflow.db` na pasta atual.

**Fix:**

- 03: `--backend-store-uri "sqlite:///data/mlflow.db"`.
- 01/02: `./mlruns`.

### 6.8 Pydantic v2

**Afeta:** 01, 02, 03 e 04.

Ver tabela de migração na seção 4.3.

### 6.9 `load_dotenv(..., override=True)`

**Sintoma:** `AuthenticationError` com chave válida (variável do Windows sobrescreve).

**Fix:** `override=True` + procurar `.env` do projeto e do EAI_10.

**Afeta:** 02 e 04 (e o wrapper do 03 indiretamente via `shared/llm_factory`).

### 6.10 `curl` no PowerShell = alias de `Invoke-WebRequest`

**Sintoma:** `-H` / `-d` não reconhecidos.

**Fix:** usar:

- `Invoke-RestMethod` com hashtable.
- `curl.exe`.
- Python `requests`.

### 6.11 `faiss-cpu` 1.8.0 × NumPy 2.x

**Sintoma:** `ValueError: input not a numpy array` no `idx.add`.

**Fix:**

```powershell
pip install -U "faiss-cpu>=1.9.0"
```

Não baixar NumPy — isso quebraria sklearn/scipy/mlflow.

**Afeta:** 04 (v1).

### 6.12 LangChain 0.x + 1.x misturado

**Sintoma:** `ModuleNotFoundError: langchain_core.pydantic_v1`.

**Fix:** atualizar todos os pacotes LangChain para 1.x.

**Afeta:** 04 (v3).

### 6.13 pyarrow com DLL quebrada (Windows)

**Sintoma:** `ImportError: DLL load failed` (Streamlit).

**Fix:** remover pip+conda e reinstalar via conda-forge (pyarrow 23.x), evitando NumPy 2.x.

**Afeta:** 02 (Streamlit opcional).

### 6.14 Data leakage (01; 02 v1)

**Causa:** imputação (01) ou features agregadas sobre o dataset inteiro (02 v1) antes do split → métricas infladas.

**Correção:** corrigido no treino ativo:
- 01: só a imputação.
- 02: v1 → legacy; v2/v3 → features online.

### 6.15 Train-serving skew (02 v2)

**Causa:** features do treino vs API stateless → PR-AUC 0,877 → 0,760.

**Correção:** corrigido na v3 (`StateManager` + `compute_online_features`, replay prova igualdade).

### 6.16 Base sem sinal de co-compra (03)

**Causa:** `DBVendas.db` sintético, lift ~1,0.

**Observação:** v2 (CF) agrupa por preço; v3 (content) não depende disso.

### 6.17 Cold-start (02 v2/v3, 03 v2/v3)

**Sintoma:** cliente sem histórico.

**Solução:** fallback para popularidade (`v1-fallback-coldstart`).

### 6.18 `mlflow.db` com schema antigo vs 3.18

**Comportamento:** MLflow atualiza tabelas automaticamente.

**Se ocorrer erro:** apagar `data/mlflow.db` e retreinar (03).

---

## 7. O que não está aqui

- **Código dos projetos:** cada um está em sua pasta, com `AGENT_CONTEXT.md` próprio.
- **`shared/` (bootstrap, llm_factory, tool_runner):** documentado no EAI_10 (não modificar).
- **Notebooks dos submódulos 01–07 do EAI_10:** estão na raiz do EAI_10.
- **Dados (`data/raw`, `chroma_db`, `mlflow.db`, `DBVendas.db`):** dentro de cada projeto ou no nível compartilhado; não reproduzidos aqui.
- **Artefatos binários (`*.pkl`, `*.csv`, `*.png`):** gerados pelos treinos/reindexação.
- **`_legacy/` de cada projeto:** referência histórica (01: docs antigos; 02: código v1; 04: `test/`).
- **`.env`:** segredos; só as chaves documentadas.

---

## 8. Conexões com o EAI_10

### Submódulos e projetos relacionados

| Submódulo EAI_10 | Projeto(s) que aplica |
|---|---|
| 01_Fundamentos_MLOps | 01 (pipeline, MLflow) |
| 02_ML_Production | 01 (FastAPI), 02 (FastAPI stateful), 03 (FastAPI agregador), 04 (FastAPI + Flask) |
| 03_Monitoramento_ML | 02 (`monitoring/monitor.py`), 03 (`monitoring/drift.py`) |
| 04_LLMOps | 02 (`src/llm/`), 03 (`shared/llm_factory` + explainer), 04 (RAG + LangChain) |
| 05_RAG_Production | 04 (RAG sobre AGENT_CONTEXT.md) |
| 06_AgentOps | 04 (`shared/tool_runner` importado; RAG direto) |
| 07_FinOps_e_Custos | 02 (custo por insight), 03 (custo por explicação), 04 (custo por pergunta) |

### Componentes compartilhados

- `shared/bootstrap.py` — usado por 03 e 04.
- `shared/llm_factory.py` — usado por 03 (via wrapper).
- `shared/tool_runner.py` — importado por 04 (compat; fluxo é RAG direto).

### Dados do EAI_10 que não são utilizados pelos projetos

- `data/mlflow/mlflow.db` do EAI_10 (`sentiment_classifier`, `iris_classifier`, `fraud-dummy-classifier`) — não é usado pelos projetos:
  - 01/02 usam `mlruns/`.
  - 03 usa `data/mlflow.db` do próprio projeto.
- `data/chroma_db/` do EAI_10 (app de chat) — não é o mesmo que 04 usa.

---

## 9. FAQ (10+)

### 1. Qual projeto para qual cenário?

| Cenário | Projeto |
|---|---|
| MLOps clássico (treino → MLflow → API + registry) | 01 |
| Multi-versão + train-serving skew + monitoring + LLM | 02 |
| Sistema de recomendação (CF + content + LLM) | 03 |
| RAG sobre documentação técnica | 04 |

### 2. Por que 01 e 02 são self-contained e 03/04 usam `shared/`?

01/02 foram migrados com `Path(__file__)` (deploy simples, sem dependências centrais); 03 usa `shared/llm_factory` (explicações) e 04 usa `shared/bootstrap` (paths centralizados) — decisão de reuso do EAI_10.

### 3. Onde está cada doc individual?

`Projetos/<projeto>/AGENT_CONTEXT.md` (10 seções) e `README.md` (7 seções).

### 4. MLflow: file store ou SQLite?

- 01/02: file store (`mlruns/`) com `MLFLOW_ALLOW_FILE_STORE=true`.
- 03: SQLite (`data/mlflow.db`).
- 04: não usa.

O SQLite é o recomendado pelo MLflow 3.13+; o file store é mais simples para projetos self-contained.

### 5. Qual a diferença entre 01 e 02?

01 é um pipeline clássico (uma versão, registry, API simples). 02 explora múltiplas versões, skew treino/API, monitoring de drift e camada LLM assíncrona (queue+worker).

### 6. 02 tem registry?

Não — só tracking. A API carrega de `artifacts/model_vX/` via `joblib.load`.

O 01 é o único com registry (`Diabetes_RF` + alias `production`).

### 7. 03 usa o mesmo `mlflow.db` do EAI_10?

Não — o 03 tem seu `data/mlflow.db`.

O `data/mlflow/mlflow.db` do EAI_10 tem outros modelos e não é tocado.

### 8. 04 usa o mesmo `chroma_db/` do EAI_10?

Não — o 04 usa `Especialista_em_AI_New/data/chroma_db/` (índice de 2.502 chunks sobre `AGENT_CONTEXT.md` do curso).

O `data/chroma_db/` do EAI_10 (app de chat) é outro índice.

### 9. Todos usam Pydantic v2?

Sim.

### 10. Todos usam Docker?

Sim.

- 01/02 com context = projeto.
- 03/04 com context = raiz do EAI_10 (para incluir `shared/`).

### 11. Qual a métrica principal de cada projeto?

- 01: ROC-AUC (0.8311).
- 02: PR-AUC (0.8768 v3).
- 03: coverage (83,0% v2) + PR-AUC do ALS.
- 04: cobertura do corpus (2.502 chunks) + fidelidade das respostas.

### 12. Onde estão os números reais de validação?

Na seção "Resultados validados" dos READMEs individuais e na seção 5 dos `AGENT_CONTEXT.md` individuais.

### 13. Como adicionar um 5º projeto?

Criar `Projetos/05_<nome>/` com:

- `AGENT_CONTEXT.md` (10 seções).
- `README.md` (7 seções).

Seguir o padrão EAI_10 e adicionar o projeto à tabela da seção 5 deste documento e ao README agregado.

---

## 10. Tags de Busca

```text
#mlops #llmops #agentops #mlflow #fastapi #flask #pydantic-v2 #rag
#langchain #chromadb #faiss #drift-detection #psi #train-serving-skew
#data-leakage #model-registry #shared-bootstrap #shared-llm-factory
#shared-tool-runner #docker #eai10 #projetos #diabetes
#fraud-detection #recommendation-system #assistente-tecnico #migracao-eai10
```

---

## Informações do documento

**Versão:** 1.0 (padrão EAI_10)  
**Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
**Submódulo:** Projetos  
**Última atualização:** Dezembro 2026

---