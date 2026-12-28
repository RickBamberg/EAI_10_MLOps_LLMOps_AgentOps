# 🔧 EAI_10 — MLOps, LLMOps & AgentOps

O módulo **operacional** do curso Especialista em IA. Cobre o ciclo de vida completo de sistemas de ML e LLM em produção: versionamento, deploy, monitoramento, operação de agentes, RAG em produção e FinOps.

**Frase-âncora**: *"Modelo treinado ≠ modelo em produção."*

**7 submódulos (30 notebooks) + 4 projetos** (migrados e validados).

---

## 1. Pitch

Construir modelos é o EAI_01–09. **Operá-los** é o EAI_10.

Este módulo responde: como versionar código, dados, modelo e prompt (`01`)? Como servir de verdade — API tipada, container, registry (`02`)? Como saber se o modelo está degradando e o que fazer (`03`)? Como versionar prompts, cachear, rotear, testar A/B e deployar LLM (`04`)? Como manter um índice RAG atualizado, monitorado e dimensionado (`05`)? Como operar agentes com budgets, memória, segurança, traces e eval contínua (`06`)? Quanto custa tudo isso e como otimizar (`07`)?

O módulo termina em **4 projetos práticos** que aplicam as 7 camadas: Diabetes MLOps, Detecção de Fraudes, Sistema de Recomendação e Assistente Técnico IA (RAG).

---

## 2. O que você vai ver

### 7 submódulos

| # | Submódulo | Notebooks | Frase-âncora | Foco |
|---|---|---:|---|---|
| 01 | [Fundamentos_MLOps](./01_Fundamentos_MLOps/) | 4 | "Modelo treinado ≠ modelo em produção" | Ciclo de vida, versionamento (4 dims), MLflow, CI/CD gate |
| 02 | [ML_Production](./02_ML_Production/) | 4 | "Funciona na minha máquina não é desculpa" | FastAPI, Docker, batch vs online, model registry |
| 03 | [Monitoramento_ML](./03_Monitoramento_ML/) | 4 | "Modelo bom no dia 1 pode ser ruim no dia 30" | PSI/KS/χ², dashboards, retraining triggers |
| 04 | [LLMOps](./04_LLMOps/) | 5 | "Prompt é código de produção" | Prompt versioning, cache semântico, routing, A/B, deploy LLM |
| 05 | [RAG_Production](./05_RAG_Production/) | 4 | "RAG em produção não é colocar PDF no vetor" | Ingestão contínua, incremental, monitoramento de retrieval, escala |
| 06 | [AgentOps](./06_AgentOps/) | 5 | "Agente em produção é o que não derruba custo nem vaza PII" | Runtime/budgets, memória, segurança, traces, eval contínua |
| 07 | [FinOps_e_Custos](./07_FinOps_e_Custos/) | 4 | "O KPI é custo_total / (N × pass_rate)" | Anatomia do custo, custo por útil, alavancas, FinOps |

**Total: 30 notebooks.**

### 4 projetos (aplicação prática)

| # | Projeto | Dataset | Modelo | Métrica | MLflow | `shared/` |
|---|---|---|---|---|---|---|
| 01 | [Diabetes_MLOps](./Projetos/01_Diabetes_MLOps/) | Pima (768) | RF | ROC-AUC 0.8311 | File store + registry | Não |
| 02 | [Deteccao_Fraudes_MLOps](./Projetos/02_Deteccao_Fraudes_MLOps/) | BankSim (594k) | RF v3 | PR-AUC 0.8768 | File store | Não |
| 03 | [Sistema_Recomendacao_MLOps](./Projetos/03_Sistema_Recomendacao_MLOps/) | DBVendas | Híbrido CF+TF-IDF | Coverage 83% | SQLite | Sim |
| 04 | [Assistente_Tecnico_IA](./Projetos/04_Assistente_Tecnico_IA/) | 2.502 chunks | v3 LangChain | — | — | Sim |

### Pacote central

| Componente | Arquivo | O que faz |
|---|---|---|
| Bootstrap | `shared/bootstrap.py` | Descoberta da raiz (`shared/`), `sys.path`, paths de dados (`get_data_root`, `get_chroma_path`, ...) |
| LLM | `shared/llm_factory.py` | `chat()`, `chat_stream()`, `get_provider_info()` — provider-agnóstico (deepseek/openai/anthropic/ollama) |
| Tool runner | `shared/tool_runner.py` + `tool_runner_ext.py` | Executor de function calling; parser DSML do DeepSeek; `_ext` com histórico/temperature |

---

## 3. Setup

### 3.1 Ambiente

```powershell
conda activate esp_ai
cd EAI_10_MLOps_LLMOps_AgentOps

pip install -r requirements.txt
```

**Requisitos**: Python 3.11, MLflow ≥ 3.0, scikit-learn ≥ 1.5, SciPy ≥ 1.16, Pydantic ≥ 2, FastAPI, `opentelemetry-*==1.44.0` (pin), ChromaDB ≥ 1.5, `faiss-cpu>=1.9.0`, `sentence-transformers` (CPU), LangChain 1.x (para 04/05/06), `openai`, `python-dotenv`, `tiktoken`.

### 3.2 `.env` (na raiz do EAI_10)

```text
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
LLM_STRIP_SAFETY=true
```

> `load_dotenv(..., override=True)` é **obrigatório** (variável do Windows sobrescreve o `.env`).

### 3.3 `shared/` e `data/`

- `shared/` é detectado automaticamente (os notebooks sobem a árvore até achar `shared/`).
- `data/` é a raiz de dados central (versionamento, MLflow, prompts, RAG, `agent_ops`, FinOps) — via `bs.get_data_root()`.
- `data/chroma_db/` (app de chat, 2.351 chunks) é **read-only** nos notebooks didáticos.
- `Agente_de_Vendas` (EAI_09) é case study **read-only**.

### 3.4 Docker (projetos 02/03/04)

- Build context = pasta do projeto (01/02) ou raiz do EAI_10 (03/04 — precisam de `shared/`).
- Base: `python:3.11-slim`.

---

## 4. Como usar

### 4.1 Ordem recomendada

```text
01 → 02 → 03 → 04 → 05 → 06 → 07 → Projetos
```

Cada submódulo consome artefatos do anterior (`@champion`, `mlflow.db`, `toy_sentiment_model.joblib`). Para detalhes, ver o `AGENT_CONTEXT.md` e `README.md` de cada submódulo (10/7 seções).

### 4.2 Comandos essenciais

**Rodar um notebook**: abrir o `.ipynb` na pasta do submódulo, com `esp_ai` ativo. A célula 1 faz o setup canônico (`shared.bootstrap` + `load_dotenv` + `get_provider_info`).

**Projetos**:

```powershell
# 01 Diabetes
cd Projetos/01_Diabetes_MLOps
python -m src.models.v1.train
uvicorn src.api.main:app --reload

# 02 Fraudes
cd Projetos/02_Deteccao_Fraudes_MLOps
python -m src.models.v2.train
python -m src.training.train_v3
uvicorn src.api.v3.main:app
python -m utils.test_replay_v3
python -m utils.gerar_trafego --model v3 --clientes 20
python -m monitoring.monitor --model v3 --window 1

# 03 Recomendação
cd Projetos/03_Sistema_Recomendacao_MLOps
python mlflow_tracking\train.py
uvicorn api.app:app --reload
python scripts\comparar_versoes.py --cliente 5000 --top-k 5
python monitoring\drift.py

# 04 Assistente Técnico
cd Projetos/04_Assistente_Tecnico_IA
python app.py
uvicorn api:app --port 8000 --reload
```

**MLflow UI**:

```powershell
# 01/02 (file store)
$env:MLFLOW_ALLOW_FILE_STORE = "true"
mlflow ui --backend-store-uri ./mlruns

# 03 (SQLite)
mlflow ui --backend-store-uri "sqlite:///data/mlflow.db"

# 01/02/04 (SQLite compartilhado)
mlflow ui --backend-store-uri "sqlite:///data/mlflow/mlflow.db"
```

### 4.3 Case study

`EAI_09_Agentes_e_MCP/Projetos/Agente_de_Vendas/` — lido **read-only** por 01/03/04/06/07 (logs, prompt, tools, avaliação). Não modificar.

---

## 5. Resultados validados (dezembro/2026)

### 01 Fundamentos_MLOps

- **Toy**: `acc=1.0`, `vocab=97`, serving `~2.1ms`; drift confiança `0.53` (vs `~0.85`).
- **A/B prompt**: `v2_incerto=60%`, concordância 40%.
- **MLflow**: 4 runs, `vocab=97/97/97/55`; `@champion` = v1.
- **Gate**: `@champion` 6/6; `challenger_ruim` bloqueado (`f1=0.0`, `delta=-1.0`); `challenger_bom` promovido.

### 02 ML_Production

- **FastAPI**: overhead TestClient `6.69ms`, batch speedup `20.89×`; startup 58–141ms.
- **Docker**: build 272.9s, imagem 613 MB; container p50 `41.70ms` (WSL2 overhead ~30ms).
- **Batch**: `153×` speedup (1024); scaling negativo `0.65×`/4 threads (GIL).
- **Registry**: 3 modelos (`sentiment_classifier` v3, `iris_classifier` v1, `fraud-dummy-classifier` v1).

### 03 Monitoramento_ML

- **Detector**: stable PSI `0.014`, mild `0.32` (2× crítico), extreme `12.04`.
- **Decomposição**: mild 71% num único bin (0.43–0.57).
- **Calibração**: `p95(bons)=0.166`, `p5(ruins)=1.093`; threshold 0.10 → 32% FP.
- **Janela**: `sem12 vs treino 3.42` vs `sem12 vs sem11 0.109`.
- **Health**: `93.7→11.0` (30 dias); retraining challenger 1.0, shadow 100%, canary PASSOU.
- **ROI**: `+R$600` / `+R$74.500` / `+R$1.5M` (pequeno/médio/grande).

### 04 LLMOps

- v1 100% / v2 98,33% / v3 100% (golden 60).
- **Cache hit**: 98,33% (t=0,65) → 35% (t=0,92).
- **Roteamento**: `sempre_barato` 45 tok vs `roteado` 47,4 vs `sempre_caro` 125; cache+routing economiza **84,4%**.
- **A/B n=30**: v1 100% vs v3 86,67%; McNemar `p=0,125`; CI `[-26,67%, -3,33%]`; `acc_validos=100%`, `taxa_abstencao=13,33%`.
- **Deploy**: 7 endpoints; routing por confiança (`<0,7` → caro).

### 05 RAG_Production

- **ChromaDB real**: 2.351 chunks, dim 384, 15,08 MB; `hit@k=0.909`, `MRR=0.909`, health `95,3`.
- **Latência**: `query_texts 816,9ms` vs `query_embeddings 4,99ms` (**99% é embedding**).
- **ANN**: p50 `2,25ms` (100) → `5,31ms` (20k) — estabiliza.
- **Ingestão**: `844,4 it/s` (store puro, batch 1000).

### 06 AgentOps

- **Runtime**: loop ingênuo 50 passos/20k tokens vs `AgentRuntime` **3/1.050**; `budget(8)` corta 72.750→6.200 (**−91%**).
- **Memória**: `FullHistory` 1257 tok/passo vs `Pinned+Window(6)` 389; `SlidingWindow` esquece a pergunta.
- **Segurança**: guard 8 grupos; path traversal 3/3; SQL injection 3→0 linhas; PII redigida no audit.
- **Traces**: 20 spans; sampling mantém **13/13 erros**; correlação trace↔audit 8 matches (após alinhar `args_hash`).
- **Eval**: baseline **1.0** (8/8), regressão 0.75; gate pós-deploy bloqueia.

### 07 FinOps_e_Custos

- **Custo/exec**: `R$ 0,002943` (deepseek) · `R$ 0,001616` (gpt-4o-mini, −45%) · `R$ 0,02693` (gpt-4o, 9,2×).
- **100k exec/dia**: `R$ 8.828/mês`; `budget(8)` `R$ 2.691/mês`; sem budget `R$ 61.166/mês` (**69×**).
- **Cache de prefixo** (system 500 tok, 10k/dia): 0% → `R$ 325/mês`; 100% → `R$ 163/mês` (−50%).
- **Custo/útil**: `pass_rate=0.75` → +33% (1/0.75); baseline `R$ 0,002943`, regressão `R$ 0,003924`.
- **Pareto**: `gpt-4o-mini` + baseline é o único não dominado.
- **Alavancas**: modelo −45% (payback 0,8d), prefix −18,3% (3,7d), semantic 30% −30% (9,1d), **routing 25% gpt-4o piora +170%**.
- **Combinação**: conservadora `R$ 4.242` (−52%), agressiva `R$ 2.970` (−66%); com routing 25% `R$ 11.692` (−32%, pior).
- **Forecast** viral 200%/mês → `R$ 1,97M` (mês 6); MAD detecta incidente (2 FP + 1); governança 108% → bloqueio.

### 4 projetos

Ver `Projetos/README.md` (seção 5) e os `README.md` individuais.

---

## 6. Armadilhas conhecidas (transversais)

> Detalhe completo no `AGENT_CONTEXT.md` (seção 6) e nos `AGENT_CONTEXT.md` de cada submódulo/projeto. As mais impactantes:

| Armadilha | Fix | Onde |
|---|---|---|
| `load_dotenv` sem `override=True` | `override=True` | todos |
| `opentelemetry-*==1.44.0` (1.46 quebra chromadb/MLflow) | pin | 05/06 |
| GPU 930M (sm_50) | `device="cpu"` / `CUDA_VISIBLE_DEVICES=-1` | 04/05/06 |
| scipy 1.14 + sklearn 1.9 | `scipy>=1.16` | todos |
| faiss-cpu 1.8.0 × NumPy 2.x | `faiss-cpu>=1.9.0` | 05 |
| LangChain 0.x/1.x misturado | atualizar todos para 1.x | 04/05 |
| `MLFLOW_ALLOW_FILE_STORE=true` | script + terminal | 01/02 |
| MLflow `artifact_path` → `name=` | `name="model"` | 01/02 |
| MLflow skops × Tree | `serialization_format="pickle"` | 01/02 |
| MLflow stages → aliases | `set_registered_model_alias` | 01/02 |
| `rm.aliases` invertido | `{alias: version}` | 01/02 |
| `mlflow ui` sem URI | `--backend-store-uri` | 03 |
| Pydantic `.dict()` / `class Config` | `.model_dump()` / `ConfigDict` | todos |
| FastAPI middleware após start | factory `build_app` | 02/04 |
| `with TestClient(app)` obrigatório | `with` | 02/04 |
| `joblib.load` no handler | carregar no `lifespan` | 02 |
| `collection.count()` para totais | `get(limit=1000)` trunca | 05 |
| embeddings numpy com `or []` | `is not None and len>0` | 05 |
| Histórico sem limite (O(N²)) | `max_steps` + Pinned+Window + truncar tool results | 06 |
| `args_hash` divergente | incluir `tool` no hash | 06 |
| `except Exception` genérico | logar tipo/status | 04/06 |
| `shell=True` / SQL f-string / path traversal | lista de args; parametrizado; `resolve()+is_relative_to` | 06 |
| PII redaction (ordem/boundaries) | cartão antes de phone; NER para livre | 06 |
| OTel SDK conflita | mapear 1:1; Collector em prod | 06 |
| LLM-as-judge sem referência | referência no prompt + rubric | 06 |
| Golden set no treino | holdout antes do fit | 03/06 |
| `pass_rate` com `n` pequeno | ampliar (≥50) | 06 |
| `tokens_est_total` não separa in/out | `usage` do provider | 07 |
| Cache de prefixo exige prefixo idêntico | não interpolar no topo | 07 |
| Routing 25% gpt-4o piora +170% | medir antes | 07 |
| Batching só offline | não serve a tempo real | 07 |
| `mean±2σ` falha com cauda longa | quantis (p95/p5) | 03 |
| `equal_width` explode | `quantile` | 03 |
| Threshold canônico 0.10 dá 32% FP | calibrar | 03 |
| Health score lagging | leading indicators | 03 |
| `for:` no Alertmanager | obrigatório | 03 |
| Labels de alta cardinalidade | só `model`/`version` | 03 |
| Câmbio USD→BRL muda | documentar data/taxa | 07 |

---

## 7. Próximos passos

### Do EAI_10

- **Capstone MCP "da vida real"** (observabilidade + evals + FinOps) — pendência do HANDOFF; aplica 06/04/07 sobre o MCP real.

### Por submódulo (detalhes nos READMEs individuais)

- **01**: cobrir `01/04` com CI/CD real (GitHub Actions) no repo.
- **02**: exercitar Postgres + S3 (MinIO) com `mlflow server` real; K8s para réplicas.
- **03**: burn-rate SLO (Google SRE); conformal prediction/calibration; data quality (Great Expectations/Pandera).
- **04**: embeddings semânticos no cache (negação/sinônimos); auth/audit em `prompt/switch`; review queue em SQL/Redis.
- **05**: migração efetiva para pgvector/Qdrant (o nb 04 gera DDL/custo); HNSW params (`M`, `efConstruction`, `efSearch`); backup/PITR.
- **06**: importar OTel SDK (com pin 1.44.0) + Collector; rate limit global (Redis); golden set ampliado; calibrar judge (kappa).
- **07**: instrumentar `usage` real no `chat()` (`_ext2`); série temporal de custo (`custo_diario.jsonl`/Prometheus); reconciliar estimativa × usage.

### Dos 4 projetos

Ver `Projetos/README.md` (seção 7 — Próximos passos).

---

**Versão**: 1.0 (padrão EAI_10)
**Módulo pai**: —
**Submódulos**: 7 (30 notebooks) · **Projetos**: 4
**Última atualização**: Dezembro 2026
