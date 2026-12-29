# 🚀 Projetos — EAI_10 MLOps, LLMOps & AgentOps

Quatro projetos práticos que cobrem o ciclo MLOps → LLMOps → AgentOps: predição de diabetes, detecção de fraude com monitoramento, sistema de recomendação híbrido e assistente técnico com RAG.

Cada projeto tem código, `AGENT_CONTEXT.md` (10 seções), `README.md` (7 seções), API FastAPI, Docker e validação.

---

## 1. Pitch

Este é o portfólio prático do EAI_10. Os quatro projetos contam uma progressão:

1. **01 — Diabetes MLOps**: treino clássico → MLflow + registry → API FastAPI.
2. **02 — Detecção de Fraudes**: v1 → v2 → v3; train-serving skew; monitoring de drift; camada LLM assíncrona.
3. **03 — Sistema de Recomendação**: CF + content-based + LLM; MLflow SQLite; API agregadora.
4. **04 — Assistente Técnico IA**: RAG sobre a documentação do curso; Flask + FastAPI; 3 backends (FAISS/ChromaDB/LangChain).

Cada projeto é **autocontido** (01, 02) ou **híbrido** (03, 04 — usa `shared/` do EAI_10). Todos foram **retreinados/validados** com o ambiente `esp_ai` (Python 3.11).

---

## 2. O que você vai ver

| # | Projeto | Dataset | Modelo ativo | Métrica principal | MLflow | LLM | `shared/` |
|---|---|---|---|---|---|---|---|
| 01 | [Diabetes_MLOps](./01_Diabetes_MLOps/) | Pima Indians (768) | RF (200/10) | ROC-AUC 0.8311 | `mlruns/` + registry | — | Não |
| 02 | [Deteccao_Fraudes_MLOps](./02_Deteccao_Fraudes_MLOps/) | BankSim (594.643) | RF v3 (200/10) | PR-AUC 0.8768 | `mlruns/` | Own (queue+worker) | Não |
| 03 | [Sistema_Recomendacao_MLOps](./03_Sistema_Recomendacao_MLOps/) | DBVendas (18.400/212) | Híbrido CF+TF-IDF | Coverage 83,0% (v2) | SQLite (`data/mlflow.db`) | `shared/llm_factory` | Sim |
| 04 | [Assistente_Tecnico_IA](./04_Assistente_Tecnico_IA/) | 2.502 chunks (EAI_00..EAI_10) | v3 LangChain/LCEL | — | — | Own (OpenAI SDK/ChatOpenAI) | Sim |

**O que cada projeto tem:**

- Código (modelos, API, features, inferência).
- `AGENT_CONTEXT.md` (10 seções) + `README.md` (7 seções).
- API FastAPI (01/02/03) ou Flask + FastAPI (04).
- Docker / Dockerfile.
- Validação end-to-end documentada.

---

## 3. Setup

**Ambiente**: `esp_ai` (Python 3.11). Dependências por projeto em `requirements.txt` (ou `requirements-dev.txt` no 02).

**MLflow:**

- 01/02 → file store (`mlruns/`) + `$env:MLFLOW_ALLOW_FILE_STORE = "true"` (MLflow 3.13+).
- 03 → SQLite (`data/mlflow.db`) — sem env var.
- 04 → não usa MLflow.

**`shared/` (03/04):** `shared/bootstrap.py`, `shared/llm_factory.py`, `shared/tool_runner.py` — do EAI_10; descoberto via `bs.setup()`/`bs.setup_from_file()`.

**`.env`:** `DEEPSEEK_API_KEY`, `LLM_MODEL` (02/03/04; 01 não usa LLM).

**Docker:**

- 01/02 → context = pasta do projeto.
- 03/04 → context = raiz do EAI_10 (para incluir `shared/`).

---

## 4. Como usar

### 4.1 Matriz de decisão

| Você quer... | Use |
|---|---|
| Pipeline MLOps clássico (treino + registry + API) | **01 Diabetes** |
| Comparar versões, medir train-serving skew, monitorar drift, ter LLM assíncrono | **02 Fraudes** |
| Sistema de recomendação (CF + content-based + explicações) | **03 Recomendação** |
| RAG sobre documentos técnicos (Flask + FastAPI) | **04 Assistente** |

### 4.2 Comandos essenciais

**01 — Diabetes**

```powershell
cd 01_Diabetes_MLOps
python -m src.models.v1.train                    # MLflow + registry + alias
uvicorn src.api.main:app --reload                # API (porta 8000)
```

**02 — Fraudes**

```powershell
cd 02_Deteccao_Fraudes_MLOps
python -m src.models.v2.train                    # v2 (file store + baseline)
python -m src.training.train_v3                  # v3 (produção)
uvicorn src.api.v3.main:app                      # API v3 stateful (porta 8000)
python -m utils.test_replay_v3                   # replay treino x API
python -m utils.gerar_trafego --model v3 --clientes 20
python -m monitoring.monitor --model v3 --window 1
```

**03 — Recomendação**

```powershell
cd 03_Sistema_Recomendacao_MLOps
python mlflow_tracking\train.py                  # MLflow SQLite
uvicorn api.app:app --reload                     # agregador v1/v2/v3 (porta 8000)
python scripts\comparar_versoes.py --cliente 5000 --top-k 5
python monitoring\drift.py                       # PSI
```

**04 — Assistente Técnico**

```powershell
cd 04_Assistente_Tecnico_IA
python app.py                                    # Flask (porta 5000)
uvicorn api:app --port 8000 --reload             # FastAPI (Swagger)
```

### 4.3 Docs individuais

Cada projeto tem seu próprio `AGENT_CONTEXT.md` (10 seções) e `README.md` (7 seções):

- **01 Diabetes** — AGENT_CONTEXT · README
- **02 Fraudes** — AGENT_CONTEXT · README
- **03 Recomendação** — AGENT_CONTEXT · README
- **04 Assistente** — AGENT_CONTEXT · README

---

## 5. Resultados validados (dezembro/2026)

### 01 — Diabetes MLOps

**Métricas** (limiar 0,5, split 70/30):

- Accuracy: 0.7489
- Precision: 0.6825
- Recall: 0.5309
- F1: 0.5972
- ROC-AUC: 0.8311

**Validado:** treino reprodutível; API 200 nos 2 formatos (PT/EN); registry `Diabetes_RF` + alias `production`; Swagger.

### 02 — Detecção de Fraudes

**v2 (limiar 0,5):**

- Precision: 0.9264
- Recall: 0.6903
- F1: 0.7911
- ROC-AUC: 0.9961
- PR-AUC: 0.8774

**v3 (limiar 0,5):**

- Precision: 0.9166
- Recall: 0.6868
- F1: 0.7852
- ROC-AUC: 0.9962
- PR-AUC: 0.8768

**Desalinhamento v2 (features stateless):** PR-AUC 0.877 → 0.760; FPs ~3,4×.

**Validado:**

- Retreino v2/v3.
- Replay 20×12 idênticas.
- Tráfego: 2.714 requisições / 0 erros.
- Latência mediana: 106 ms; P95: 160 ms.
- Monitor PSI ≤ 0,008 nas features de transação (age 0,839 — atributo do cliente, documentado).

### 03 — Sistema de Recomendação

**v1 (popularidade):**

- P@5: 0.0053
- R@5: 0.0265
- Coverage: 2,4%

**v2 (ALS):**

- P@5: 0.0046
- R@5: 0.0229
- Coverage: 83,0%

**v3 (híbrido + LLM):** recomendações coerentes com o perfil; 5/5 explicações via DeepSeek.

**Comparativo runtime (cliente 5000):**

- v1: 49,3 ms
- v2: 32,5 ms
- v3: 1466,9 ms

**Drift:** PSI 0,0005 (sem drift).

### 04 — Assistente Técnico

**Corpus:** 2.502 chunks (reindexação) — original 1.553 (FAISS) / 1.763 (ChromaDB).

**v1/v2/v3 em Flask + FastAPI:**

- HTTP 200 em `/chat`.
- 5 fontes (v2/v3 com arquivo; v1 arquivo: `""`).
- Histórico + timestamp.

**`/status`:** `pronto: true`, `rag: "carregado"`, chunks do índice.

**`/limpar`:** apaga `vX_historico_global.json`.

---

## 6. Armadilhas conhecidas (transversais)

| Armadilha | Sintoma | Fix | Afeta |
|---|---|---|---|
| GPU 930M (sm_50) | `AcceleratorError: no kernel image` | `device='cpu'` ou `CUDA_VISIBLE_DEVICES=-1` | 02, 04 |
| MLflow 3.13+ file store | maintenance mode | `MLFLOW_ALLOW_FILE_STORE=true` (script + terminal) | 01, 02 |
| `mlruns/` com path antigo | `PermissionError` | apagar `mlruns/` e recriar | 01, 02 |
| MLflow 3.x `artifact_path` | deprecation/erro | `name="model"` | 01, 02 |
| MLflow 3.x skops recusa Tree | `UntrustedTypesFoundException` | `serialization_format="pickle"` | 01, 02 |
| MLflow 3.x stages | `transition_model_version_stage` não existe | alias (`set_registered_model_alias`) | 01 |
| `mlflow ui` sem URI | cria `mlflow.db` vazio na raiz | `--backend-store-uri` | 03 |
| Pydantic v2 | `.dict()` / `class Config` | `.model_dump()` / `ConfigDict(...)` | todos |
| `load_dotenv` sem `override=True` | `AuthenticationError` | `override=True` | 02, 04 |
| `curl` no PowerShell | `-H`/`-d` não reconhecidos | `Invoke-RestMethod` / `curl.exe` | todos |
| `faiss-cpu 1.8.0 × NumPy 2.x` | `ValueError: input not a numpy array` | `faiss-cpu>=1.9.0` | 04 |
| LangChain 0.x/1.x misturado | `ModuleNotFoundError: pydantic_v1` | atualizar para LangChain 1.x | 04 |
| pyarrow DLL quebrada | `ImportError: DLL load failed` | conda-forge pyarrow 23.x | 02 |
| Data leakage | métricas infladas | split correto; features online | 01, 02 v1 |
| Train-serving skew | PR-AUC cai em produção | stateful API + `compute_online_features` | 02 v2 |
| Base sem co-compra | CF agrupa por preço | content-based (v3) | 03 |
| Cold-start | cliente sem histórico | fallback popularidade | 02, 03 |

Detalhes completos nos `AGENT_CONTEXT.md` de cada projeto (seção 6).

---

## 7. Próximos passos

### Cross-project

- Capstone MCP "da vida real" (observabilidade + evals + FinOps) — pendência do HANDOFF.
- Docs raiz do EAI_10 (`AGENT_CONTEXT.md` + `README.md` + `requirements.txt` na raiz).
- CI/CD unificado para os 4 projetos.
- FinOps: tabela de custo por operação (tokens) entre os projetos com LLM (02, 03, 04).

### Por projeto

*Detalhes nos READMEs individuais.*

**01 — Diabetes**

- Mover imputação para dentro do `ColumnTransformer` (corrigir data leakage).
- Alinhar threshold (métricas 0.5 vs API 0.3).
- Migrar API para MLflow Registry (`@production`).

**02 — Fraudes**

- Tratar cold start de `valor_relativo_cliente`.
- SHAP.
- Retreino agendado.
- Corrigir dashboard (aplicar pós-processamento da API v3).
- Remover `MAX_POR_CATEGORIA` duplicado.

**03 — Recomendação**

- Buscar base com co-compra real (lift > 1,5).
- Replicar pós-processamento v3 no dashboard.
- Cache/singleton entre routers do `api/app.py`.
- Job periódico de drift.

**04 — Assistente**

- Monitoramento de qualidade do RAG (embedding drift, recall em queda).
- Evals (faithfulness, context precision/recall).
- Preencher arquivo na v1.
- Revisar `test/teste_rapido.py`.

---

**Versão:** 1.0 (padrão EAI_10)  
**Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
**Submódulo:** Projetos  
**Última atualização:** Dezembro 2026

---