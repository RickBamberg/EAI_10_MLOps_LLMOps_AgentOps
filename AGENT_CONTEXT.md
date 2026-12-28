# AGENT_CONTEXT.md — EAI_10_MLOps_LLMOps_AgentOps

> **Propósito**: Contexto técnico completo do módulo EAI_10 (7 submódulos de notebooks + 4 projetos). Para detalhes de cada peça, ver os `AGENT_CONTEXT.md` individuais (dos submódulos e dos projetos).
> **Última atualização**: Dezembro 2026
> **Módulo pai**: — (raiz do EAI_10)
> **Submódulos**: 7 (30 notebooks) · **Projetos**: 4 (migrados e validados)

---

## 1. Resumo Executivo

**O que é o EAI_10**: o módulo operacional do curso Especialista em IA. Cobre o ciclo de vida completo de sistemas de ML e LLM — do versionamento ao deploy, do monitoramento à operação de agentes, do RAG em produção ao FinOps. É a ponte entre construir modelos/agentes (`EAI_07/08/09`) e **operá-los em produção**.

**Frase-âncora**: *"Modelo treinado ≠ modelo em produção."* O EAI_10 é a resposta operacional a essa lacuna, em 7 camadas.

### Estrutura em 7 submódulos (30 notebooks) + 4 projetos

| # | Submódulo | Notebooks | Frase-âncora | Foco |
|---|---|---:|---|---|
| 01 | Fundamentos_MLOps | 4 | "Modelo treinado ≠ modelo em produção" | Ciclo de vida, versionamento (4 dims), MLflow, CI/CD gate |
| 02 | ML_Production | 4 | "Funciona na minha máquina não é desculpa" | FastAPI, Docker, batch vs online, model registry |
| 03 | Monitoramento_ML | 4 | "Modelo bom no dia 1 pode ser ruim no dia 30" | PSI/KS/χ², dashboards, retraining triggers |
| 04 | LLMOps | 5 | "Prompt é código de produção" | Prompt versioning, cache semântico, routing, A/B, deploy LLM |
| 05 | RAG_Production | 4 | "RAG em produção não é colocar PDF no vetor" | Ingestão contínua, incremental, monitoramento de retrieval, escala |
| 06 | AgentOps | 5 | "Agente em produção é o que não derruba custo nem vaza PII" | Runtime/budgets, memória, segurança, traces, eval contínua |
| 07 | FinOps_e_Custos | 4 | "O KPI é custo_total / (N × pass_rate)" | Anatomia do custo, custo por útil, alavancas, FinOps |

### 4 projetos (aplicação prática, migrados e validados)

| # | Projeto | Dataset | Modelo | Métrica | MLflow | `shared/` |
|---|---|---|---|---|---|---|
| 01 | Diabetes_MLOps | Pima (768) | RF | ROC-AUC 0.8311 | File store + registry | Não |
| 02 | Deteccao_Fraudes_MLOps | BankSim (594k) | RF v3 | PR-AUC 0.8768 | File store | Não |
| 03 | Sistema_Recomendacao_MLOps | DBVendas | Híbrido CF+TF-IDF | Coverage 83% | SQLite | Sim |
| 04 | Assistente_Tecnico_IA | 2.502 chunks | v3 LangChain | — | — | Sim |

### Números-chave (dos notebooks, validados no `esp_ai`)

- **01**: toy `acc=1.0`, serving `~2.1ms`, drift `confiança 0.53`; A/B `v2_incerto=60%`; 4 runs MLflow `vocab=97/97/97/55`; gate `@champion` 6/6, `challenger_ruim` bloqueado.
- **02**: TestClient overhead `6.69ms`, batch speedup `20.89×`; Docker `613 MB` (build 272.9s); batch `153×` (1024); scaling negativo `0.65×`/4 threads (GIL); registry 3 modelos.
- **03**: `stable PSI 0.014` / `mild 0.32` (2× crítico) / `extreme 12.04`; calibração `p95(bons)=0.166`; threshold 0.10 → 32% FP; janela `sem12 vs treino 3.42` vs `sem11 0.109`; health `93.7→11.0`; ROI `+R$600/+R$74.500/+R$1.5M`.
- **04**: v1 100%/v2 98,33%/v3 100%; cache hit `98,33%→35%`; roteamento economiza **84,4%**; A/B n=30 McNemar `p=0,125`, `acc_validos=100%`, `abstenção=13,33%`; deploy 7 endpoints.
- **05**: 2.351 chunks, dim 384, 15,08 MB; `hit@k=0.909`, `MRR=0.909`, health `95,3`; `query_texts 816,9ms` vs `query_embeddings 4,99ms` (**99% é embedding**); 844,4 it/s ingestão.
- **06**: runtime ingênuo 50 passos/20k tokens vs `AgentRuntime` **3/1.050**; `budget(8)` corta 72.750→6.200 (**−91%**); `Pinned+Window(6)` 389 vs `FullHistory` 1257 tok/passo; guard 8 grupos; sampling mantém **13/13 erros**; eval baseline **1.0** (8/8), regressão 0.75.
- **07**: custo/exec `R$ 0,002943` (deepseek) / `R$ 0,001616` (gpt-4o-mini, −45%); 100k exec/dia → `R$ 8.828/mês`; sem budget → `R$ 61.166/mês` (**69×**); modelo −45% (payback 0,8d), prefix cache −18,3% (3,7d), semantic −30% (9,1d), **routing 25% gpt-4o piora +170%**; combinação conservadora R$ 4.242 (−52%), agressiva R$ 2.970 (−66%); viral 200%/mês → R$ 1,97M/mês (mês 6).

### Ambiente

`esp_ai` (Python 3.11), MLflow 3.18, scikit-learn 1.9, SciPy 1.17, Pydantic v2, `opentelemetry-*==1.44.0`, ChromaDB 1.5.9, LangChain 1.x, `faiss-cpu>=1.9.0`, `sentence-transformers` (CPU), DeepSeek (`deepseek-chat`) como provider default.

### Decisões arquiteturais

- **`shared/`** central: `bootstrap`, `llm_factory`, `tool_runner` (+ `_ext`). **Não modificar** `tool_runner.py` (se precisar estender, criar `_ext2.py`).
- **`data/`** centralizado via `bs.get_data_root()` (`data/versions/`, `data/mlflow/`, `data/agent_ops/`, `data/chroma_db/`, etc.).
- **Docs em 10/7 seções** (AGENT_CONTEXT + README) para cada submódulo e cada projeto.
- **Projetos**: 01/02 self-contained; 03/04 híbridos (usam `shared/`).

---

## 2. Estrutura de Arquivos

```text
EAI_10_MLOps_LLMOps_AgentOps/
├── AGENT_CONTEXT.md              # este arquivo (10 seções)
├── README.md                     # pitch + uso (7 seções)
├── requirements.txt              # dependências consolidadas
│
├── shared/                       # pacote central (NÃO modificar tool_runner.py)
│   ├── bootstrap.py              # bs.setup(), bs.setup_from_file(), get_project_root(), get_data_root(), get_cache_path(), get_chroma_path(), get_historico_path()
│   ├── llm_factory.py            # chat(), chat_stream(), get_provider_info() — provider-agnóstico
│   ├── tool_runner.py            # executar_com_tools(), ToolRunner (parser DSML DeepSeek)
│   └── tool_runner_ext.py        # executar_com_tools_detalhado() — com histórico/temperature
│
├── 01_Fundamentos_MLOps/         # 4 notebooks (19/20/23/21 células)
│   ├── AGENT_CONTEXT.md + README.md
│   ├── 01_ciclo_de_vida_ml.ipynb
│   ├── 02_versionamento.ipynb
│   ├── 03_mlflow_introducao.ipynb
│   └── 04_ci_cd_para_ml.ipynb
│
├── 02_ML_Production/             # 4 notebooks (22/22/19/22 células)
│   ├── AGENT_CONTEXT.md + README.md
│   ├── 01_api_com_fastapi.ipynb
│   ├── 02_docker_para_ml.ipynb
│   ├── 03_batch_vs_online.ipynb
│   └── 04_model_registry.ipynb
│
├── 03_Monitoramento_ML/          # 4 notebooks (20/20/21/21 células)
│   ├── AGENT_CONTEXT.md + README.md
│   ├── 01_drift_detection.ipynb
│   ├── 02_psi_e_metricas.ipynb
│   ├── 03_dashboards_de_monitoramento.ipynb
│   └── 04_retraining_triggers.ipynb
│
├── 04_LLMOps/                    # 5 notebooks
│   ├── AGENT_CONTEXT.md + README.md
│   ├── 01_versionamento_de_prompts.ipynb
│   ├── 02_caching_semantico.ipynb
│   ├── 03_roteamento_em_producao.ipynb
│   ├── 04_ab_testing_llm.ipynb
│   └── 05_deploy_llm_app.ipynb
│
├── 05_RAG_Production/            # 4 notebooks
│   ├── AGENT_CONTEXT.md + README.md
│   ├── 01_ingestao_continua.ipynb
│   ├── 02_atualizacao_incremental.ipynb
│   ├── 03_monitoramento_de_retrieval.ipynb
│   └── 04_escalabilidade_vector_store.ipynb
│
├── 06_AgentOps/                  # 5 notebooks
│   ├── AGENT_CONTEXT.md + README.md
│   ├── 01_agent_runtime.ipynb
│   ├── 02_memoria_em_producao.ipynb
│   ├── 03_permissoes_e_seguranca.ipynb
│   ├── 04_traces_de_execucao.ipynb
│   └── 05_avaliacao_continua.ipynb
│
├── 07_FinOps_e_Custos/           # 4 notebooks
│   ├── AGENT_CONTEXT.md + README.md
│   ├── 01_custos_de_inferencia.ipynb
│   ├── 02_cost_per_useful_agent.ipynb
│   ├── 03_otimizacao_de_custos.ipynb
│   └── 04_finops_para_ia.ipynb
│
├── Projetos/                     # 4 projetos migrados e validados
│   ├── AGENT_CONTEXT.md + README.md    # visão agregada
│   ├── 01_Diabetes_MLOps/
│   ├── 02_Deteccao_Fraudes_MLOps/
│   ├── 03_Sistema_Recomendacao_MLOps/
│   └── 04_Assistente_Tecnico_IA/
│
└── data/                         # raiz de dados do "projetão" (via bs.get_data_root())
    ├── versions/                 # versionamento caseiro (01/02)
    ├── mlflow/                   # MLflow SQLite (01/02/04; + registry multi-modelo no 02/04)
    ├── ci_gate_log.jsonl         # audit log do gate (01/04)
    ├── drift_alerts.jsonl        # alertas (03/01)
    ├── drift_metrics.jsonl       # métricas PSI (03/02)
    ├── dashboard_metrics.jsonl   # série temporal (03/03)
    ├── alertmanager_rules.yaml   # Prometheus (03/03)
    ├── grafana_dashboard.json    # Grafana (03/03)
    ├── challenger.joblib         # modelo retreinado (03/04)
    ├── prompts/{v1,v2,v3}/       # system.md + meta.json (04/01)
    ├── prompts/active.json       # prompt ativo (04/01)
    ├── rag_ingestion/            # workspace didático de ingestão (05/01)
    ├── rag_ingestion_incr/       # workspace incremental (05/02)
    ├── rag_monitoring/baseline.json  # baseline de retrieval (05/03)
    ├── rag_scaling_test/         # coleções sintéticas (05/04)
    ├── chroma_db/                # ChromaDB real (agent_contexts, 2.351 chunks) — READ-ONLY
    ├── agent_ops/                # runtime_traces, memory_checkpoint, security_audit, traces_spans, traces_summary, eval_baseline
    ├── docker_build/             # build context do container (02/02)
    ├── etl_output.csv            # saída ETL (02/03)
    ├── toy_sentiment_model.joblib # modelo toy (01/01)
    └── finops/                   # série de custo diário (opcional, 07/04)
```

Artefatos de case study (fora do EAI_10): `EAI_09_Agentes_e_MCP/Projetos/Agente_de_Vendas/` — **read-only** para 01/03/04/06/07.

---

## 3. Glossário PT/EN

### Termos transversais

| PT | EN | Definição curta |
|---|---|---|
| Ciclo de vida | Lifecycle | 6 fases: definição → dados → modelagem → empacotamento → serving → monitoramento |
| Versionamento | Versioning | 4 dimensões: código, dados, modelo, prompt |
| Rastreamento | Tracking | Registro de params/métricas/artefatos (MLflow runs) |
| Run | Run | Uma execução de treino/avaliação com `run_id` único |
| Model Registry | Model Registry | Catálogo de modelos versionados, com aliases |
| Alias | Alias | Nome simbólico (`@champion`, `@production`) → versão |
| Gate | Gate | Conjunto de testes bloqueantes (CI/CD, pós-deploy) |
| Champion / Challenger | Champion / Challenger | Modelo em tráfego / candidato a substituí-lo |
| Rollback | Rollback | Reverter `@champion` via troca de alias |
| Golden set | Golden set | Conjunto curado de exemplos canônicos, fora do treino |
| Drift | Drift | Mudança na distribuição dos dados/predições ao longo do tempo |
| PSI | Population Stability Index | Divergência entre distribuições via bins (simétrica) |
| KS | Kolmogorov-Smirnov | Distância máxima entre CDFs (2 amostras) |
| χ² | Chi-square | Diferença de frequências categóricas |
| Health score | Health score | Agregação de sinais em 0–100 |
| Shadow mode / Canary | Shadow / Canary | Modelo em paralelo sem servir / promoção gradual |
| Catastrophic forgetting | Catastrophic forgetting | Modelo esquece padrões antigos ao treinar só com novos |
| RAG | Retrieval-Augmented Generation | Busca + geração |
| Chunk | Chunk | Pedaço de documento indexado |
| Embedding | Embedding | Vetor numérico de texto |
| ANN / HNSW | Approximate Nearest Neighbor / HNSW | Busca vetorial aproximada / índice de grafos |
| Runtime | Agent runtime | Loop instrumentado com budgets e stop conditions |
| Budget | Budget | `max_steps`, `max_tool_calls`, `max_repeated_calls`, `max_tool_errors`, `timeout_s` |
| Loop detection | Loop detection | Repetição da mesma tool+args detectada por hash |
| Allowlist | Allowlist | Lista explícita de tools permitidas (default deny) |
| PII redaction | PII redaction | Mascarar CPF/email/telefone/cartão antes de logar |
| Trace / Span | Trace / Span | Execução inteira / passo, com `trace_id`/`span_id` |
| `traceparent` | W3C traceparent | Header de propagação `00-<trace>-<span>-<flags>` |
| Sampling | Sampling | Head / tail / combinado |
| LLM-as-judge | LLM-as-judge | LLM avalia qualidade textual com rubric |
| Custo de inferência | Inference cost | `tokens_in×preço_in + tokens_out×preço_out (+ cache_hit)` |
| Cache de prefixo | Prompt caching | Prefixo idêntico no início → input mais barato |
| Cache semântico | Semantic cache | Query similar → não chama LLM |
| Roteamento | Routing | Query simples → barato; complexa → caro |
| Custo por útil | Cost per useful result | `custo_total / (N × pass_rate)` — o KPI do 07 |
| `pass_rate` | Pass rate | Fração de execuções que passam na eval |
| Abstenção | Abstention | Saída `incerto` → revisão humana |
| Pareto | Pareto frontier | Pontos não dominados (`pass_rate` × custo/útil) |
| Payback | Payback | `custo_implementação / economia_mensal` |
| Forecast | Forecast | Cenários linear / crescimento / viral |
| Showback / Chargeback | Showback / Chargeback | Informa / debita (`cost_center` do time) |
| Anomalia | Anomaly detection | Threshold fixo / z-score / MAD / explosão (ratio 7d) |
| Guardrail | Guardrail | Defesa em camadas (runtime, cota, custo/exec, provider) |
| `shared/` | — | Pacote central (`bootstrap`, `llm_factory`, `tool_runner`) |
| `args_hash` | — | Contrato entre módulos: `sha8(f"{tool}::{args_json}")` |

---

## 4. Padrões (transversais)

### 4.1 Setup canônico (todos os notebooks e scripts)

```python
# 1. Localiza raiz subindo até achar shared/
_p = Path.cwd()  # (ou Path(__file__) em scripts)
while _p != _p.parent and not (_p / "shared").is_dir():
    _p = _p.parent
sys.path.insert(0, str(_p))

import shared.bootstrap as bs
bs.setup()
load_dotenv(bs.get_project_root() / ".env", override=True)

from shared.llm_factory import chat, get_provider_info
print(get_provider_info())  # Provider / Modelo / Strip
```

> `load_dotenv(..., override=True)` é **obrigatório** — variável de ambiente do Windows sobrescreve o `.env` (sintoma: `AuthenticationError` com chave válida).

### 4.2 Paths de dados (via `bs`)

| Função | Resolve para |
|---|---|
| `bs.get_project_root()` | raiz do EAI_10 (onde está `shared/`) |
| `bs.get_data_root()` | `data/` (raiz de dados do projetão) |
| `bs.get_cache_path()` | `data/cache/` |
| `bs.get_chroma_path()` | `data/chroma_db/` |
| `bs.get_historico_path()` | `data/historico/` |
| `bs.get_finetune_path()` | `data/finetune/` |

**Nunca hardcode paths de dados.**

### 4.3 LLM via `shared/llm_factory`

```python
from shared.llm_factory import chat, chat_stream, get_provider_info
resposta = chat(prompt=..., system=..., temperature=0.0, max_tokens=250)
```

- Provider controlado pelo `.env`: `LLM_PROVIDER=deepseek|openai|anthropic|ollama`, `LLM_MODEL`, `*_API_KEY`.
- `temperature=0.0` para classificação/A-B; `0.2` para insights.
- `chat()` **não aceita** `tools=` — para function calling usar `shared/tool_runner.py` / `tool_runner_ext.py`.
- `max_tokens` baixo em classificação; cuidado com loops — `tool_runner_ext` não limita histórico (`max_historico=False`, `truncates=False`) — o runtime (06/01) limita.
- `<ds_safety>` do DeepSeek é removido pelo `llm_factory` (controlado por `LLM_STRIP_SAFETY`).

### 4.4 MLflow (transversal)

| Aspecto | Padrão |
|---|---|
| Backend | SQLite (`data/mlflow/mlflow.db`) ou file store (`mlruns/`) |
| Env var (file store) | `MLFLOW_ALLOW_FILE_STORE=true` (script e terminal para `mlflow ui`) |
| Tracking URI | absoluto (`sqlite:///.../data/mlflow/mlflow.db` ou `file:///.../mlruns`) |
| `log_model` | `mlflow.sklearn.log_model(pipeline, name="model", serialization_format="pickle")` |
| Alias (MLflow 3.x) | `client.set_registered_model_alias(name, alias, version)` (não `transition_model_version_stage`) |
| Registry API | `client.get_registered_model(name)` (não `_get_registered_model`) |
| `rm.aliases` | `{alias_name: version_str}` |
| skops × árvore | `skops_trusted_types=["sklearn.tree._tree.Tree"]` ou `serialization_format="pickle"` |
| `mlflow ui` | `--backend-store-uri` explícito (sem flag → cria `mlflow.db` vazio no CWD) |

### 4.5 Pydantic v2 (todos)

| v1 (quebra) | v2 (correto) |
|---|---|
| `.dict()` | `.model_dump()` |
| `class Config: allow_population_by_field_name` | `model_config = ConfigDict(populate_by_name=True)` |
| `class Config: json_schema_extra` | `model_config = ConfigDict(json_schema_extra=...)` |
| `Field(..., alias="X")` | continua igual |
| `class Config` + `model_config` juntos | `PydanticUserError: config-both` — usar só `model_config` |

### 4.6 FastAPI (02/04)

- Factory (`build_app(with_middleware=...)`) — middleware é construção, não runtime.
- `with TestClient(app) as client:` obrigatório — senão `lifespan` não roda.
- `lifespan` carrega modelo no startup (não no handler — 50–100ms por request).
- Pydantic v2 em request/response.
- `HTTPException` para erros padronizados.
- `async def` só quando há I/O não bloqueante real.

### 4.7 Embeddings (CPU obrigatório neste ambiente)

- GPU GeForce 930M (sm_50) incompatível com PyTorch CUDA atual (sm_70+) → `AcceleratorError: no kernel image`.
- Fix: `SentenceTransformer(..., device="cpu")` ou `$env:CUDA_VISIBLE_DEVICES = "-1"`.
- `all-MiniLM-L6-v2` (384 dims) é o modelo padrão.
- `normalize_embeddings=True` → similaridade = produto interno.

### 4.8 RAG / ChromaDB (05)

- `collection.count()` para totais — `get(limit=1000)` trunca (é amostra).
- Leitura paginada (`get(limit=batch, offset=...)`) para health check completo.
- `data/chroma_db/` (`agent_contexts`, 2.351 chunks) é **read-only** nos notebooks didáticos; testes em `data/rag_ingestion*/` e `data/rag_scaling_test/`.
- `chunk_hash = sha256(texto)[:16]`, `doc_hash = sha256(normalizado)[:16]` — content-addressed.
- `ref_count` para dedup global; limpar órfãos só com `ref_count==0`.
- Snapshot/rollback precisa corpus + manifesto + store.

### 4.9 AgentOps (06)

- `AgentRuntime` com budgets (`max_steps=8`, `max_tool_calls=10`, `max_repeated_calls=2`, `max_tool_errors=2`, `timeout_s=30`).
- Loop detection por `(tool, args_hash)` — `_args_hash(tool, args) = sha8(f"{tool}::{args_json_sort_keys}")`.
- Memória: `PinnedObjective + SlidingWindow` (sweet spot 389 tok/passo vs `FullHistory` 1257).
- `ToolGuard`: allowlist + níveis (read/write/destructive/admin) + rate limit + PII redaction + audit JSONL.
- Traces: `Span` + `Tracer` OTel-like; `traceparent` W3C; sampling combinado (head 20% ou tail se erro/lento).
- Eval contínua: 4 camadas (regras → runtime → LLM-as-judge com rubric → humano); gate pós-deploy (`pass_rate ≥ 0.90`, `judge_mean ≥ 0.75`, regressão `≥ −0.05`).
- **Não** importar OTel SDK (conflito 1.44 vs 1.46) — mapeamento 1:1 local; em prod pinar `opentelemetry-*==1.44.0` + Collector.

### 4.10 FinOps (07)

- KPI: `custo_por_util = custo_total / (N × pass_rate)` — sempre com `pass_rate` e `n` do golden set.
- Tokens: `tiktoken` (se instalado) com fallback `len//4`; a fonte de verdade é o `usage` do provider.
- Preços em USD/1M tokens + `USD_BRL` com data/câmbio documentados.
- Cache key inclui `prompt_hash` (mudar prompt invalida).
- Ordem de ataque das alavancas: modelo → prefix cache → budget/memória → semantic cache → routing → batching (só offline).
- Combinação multiplicativa (0.55 × 0.82), não soma de percentuais.
- Anomalia: threshold fixo + MAD + explosão (ratio vs 7d > 3); z-score distorce com outliers multi-dia.
- Governança: warning 80% / critical 100% / `allow_overage=false` / exceção com aprovação + prazo.

### 4.11 Docs

- **10 seções** no `AGENT_CONTEXT.md` (Resumo Executivo; Estrutura; Glossário PT/EN; Padrões; Notebooks; Erros Comuns/Armadilhas; O que não está aqui; Conexões; FAQ; Tags).
- **7 seções** no `README.md` (Pitch; O que você vai ver; Setup; Como usar; Resultados validados; Armadilhas; Próximos passos).
- Rodapé obrigatório: Versão / Módulo pai / Submódulo / Última atualização.
- Entrega célula por célula (markdown + python), nunca `.ipynb` em JSON.
- Minimal-diff para projetos existentes.

### 4.12 Entrega / modificação de código

- **Não modificar** `shared/tool_runner.py` nem `shared/tool_runner_ext.py` (usados por EAI_07/08/09). Se precisar estender, criar `_ext2.py`.
- **Não modificar** `Agente_de_Vendas` (case study, read-only).
- **Não modificar** `data/chroma_db/` do app de chat (read-only nos notebooks didáticos).
- Não fazer patch in-place em arquivo compartilhado — criar `_ext2.py`/`_v2.py`.
- `requirements.txt`: nunca `shared @ file:...`; nunca libs não usadas; versões `>=` em dev, fixar em prod.

---

## 5. Notebooks (visão por submódulo)

> Para detalhe completo (números, células, o que cada notebook faz), ver o `AGENT_CONTEXT.md` do submódulo.

### 01_Fundamentos_MLOps (4 notebooks)

| Notebook | Foco |
|---|---|
| `01_ciclo_de_vida_ml.ipynb` | Ciclo de vida recorrente; serving (~2.1ms) vs treino; drift sintético (confiança 0.53 vs 0.85) |
| `02_versionamento.ipynb` | 4 dimensões (código/dados/modelo/prompt); A/B de prompt (`v2_incerto=60%`) |
| `03_mlflow_introducao.ipynb` | MLflow Tracking + Registry; 4 runs (`vocab=97/97/97/55`); `@champion` |
| `04_ci_cd_para_ml.ipynb` | Gate (6 testes); `challenger_ruim` bloqueado; `challenger_bom` promovido; rollback |

### 02_ML_Production (4 notebooks)

| Notebook | Foco |
|---|---|
| `01_api_com_fastapi.ipynb` | FastAPI tipada; lifespan; factory; Pydantic v2; TestClient (6.69ms overhead) |
| `02_docker_para_ml.ipynb` | Docker multi-stage; non-root; health check; imagem 613 MB |
| `03_batch_vs_online.ipynb` | Batch (153×) vs online vs híbrido (fila+polling); GIL (0.65×/4 threads) |
| `04_model_registry.ipynb` | Registry multi-modelo; linhagem; staging/production; Postgres+S3 |

### 03_Monitoramento_ML (4 notebooks)

| Notebook | Foco |
|---|---|
| `01_drift_detection.ipynb` | PSI/KS/χ²; 4 batches (stable/mild/severe/extreme) |
| `02_psi_e_metricas.ipynb` | Decomposição por bin; binning; calibração (p95/p5); janela deslizante |
| `03_dashboards_de_monitoramento.ipynb` | Health score; série 30 dias; Prometheus; Grafana; Alertmanager |
| `04_retraining_triggers.ipynb` | 6 ações; shadow; canary; ROI; janela 70/30 |

### 04_LLMOps (5 notebooks)

| Notebook | Foco |
|---|---|
| `01_versionamento_de_prompts.ipynb` | `PromptRegistry`; 3 versões; golden 60 amostras |
| `02_caching_semantico.ipynb` | `SemanticCache` TF-IDF; sweep threshold; falso hit em negação |
| `03_roteamento_em_producao.ipynb` | Barato vs caro; cache+routing (−84,4%); confiança routing |
| `04_ab_testing_llm.ipynb` | McNemar; bootstrap CI; `incerto` como saída válida |
| `05_deploy_llm_app.ipynb` | FastAPI 7 endpoints; `/prompt/switch`; `/review/queue` |

### 05_RAG_Production (4 notebooks)

| Notebook | Foco |
|---|---|
| `01_ingestao_continua.ipynb` | Ingestão idempotente; docs novos/alterados/removidos/ignorados |
| `02_atualizacao_incremental.ipynb` | `chunk_store` global com `ref_count`; snapshots; rollback |
| `03_monitoramento_de_retrieval.ipynb` | Health check (2.351 chunks); hit@k/MRR; baseline/drift; Prometheus |
| `04_escalabilidade_vector_store.ipynb` | Decomposição latência (embedding 99%); ANN; multi-tenant; custo |

### 06_AgentOps (5 notebooks)

| Notebook | Foco |
|---|---|
| `01_agent_runtime.ipynb` | `AgentRuntime`; budgets; loop detection; 4 cenários |
| `02_memoria_em_producao.ipynb` | FullHistory vs Sliding vs Summarizing vs TTL vs Pinned+Window; checkpoint |
| `03_permissoes_e_seguranca.ipynb` | Matriz de permissões; path traversal; SQL injection; prompt injection; PII redaction; `ToolGuard`; audit |
| `04_traces_de_execucao.ipynb` | `Span`/`Tracer`; `traceparent`; sampling; correlação trace↔audit (`args_hash` contrato) |
| `05_avaliacao_continua.ipynb` | 4 camadas; golden 8 itens (2 segurança); LLM-as-judge; gate pós-deploy; sampling |

### 07_FinOps_e_Custos (4 notebooks)

| Notebook | Foco |
|---|---|
| `01_custos_de_inferencia.ipynb` | Tabela de preços; custo por cenário; extrapolação 100k/dia; cache de prefixo; unit economics |
| `02_cost_per_useful_agent.ipynb` | custo/útil; trade-off abstenção × erro; Pareto |
| `03_otimizacao_de_custos.ipynb` | 6 alavancas; ROI/payback; combinação multiplicativa; break-even |
| `04_finops_para_ia.ipynb` | Orçamento por time; forecast; showback/chargeback; anomalia (MAD/explosão); governança |

---

## 6. Erros Comuns / Armadilhas (transversais)

> As armadilhas específicas estão no `AGENT_CONTEXT.md` de cada submódulo (seção 6). Aqui ficam as transversais (que cruzam módulos/projetos).

### Ambiente / `.env`

- `load_dotenv` sem `override=True` → `AuthenticationError` com chave válida (variável do Windows sobrescreve o `.env`).
- `opentelemetry-*==1.44.0` (1.46 quebra chromadb/MLflow com `_ExtendedAttributes`).
- GPU GeForce 930M (sm_50) incompatível com PyTorch CUDA atual (sm_70+) → `AcceleratorError: no kernel image`. Fix: `device="cpu"` / `CUDA_VISIBLE_DEVICES=-1`.
- scipy 1.14 + sklearn 1.9 → `ImportError: _promote`; usar `scipy>=1.16`.
- faiss-cpu 1.8.0 × NumPy 2.x → `ValueError: input not a numpy array` no `idx.add`. Fix: `faiss-cpu>=1.9.0` (não baixar NumPy — quebra sklearn/scipy/mlflow).
- LangChain 0.x + 1.x misturado → `ModuleNotFoundError: langchain_core.pydantic_v1`. Fix: atualizar todos para 1.x.
- pyarrow DLL quebrada (Streamlit no Windows) → `ImportError: DLL load failed`. Fix: remover pip+conda e reinstalar via conda-forge (pyarrow 23.x).
- `mlflow-skinny` + `mlflow` no mesmo ambiente → `ImportError: IS_TRACING_SDK_ONLY`. Fix: só `mlflow` completo.

### MLflow 3.x

- `MLFLOW_ALLOW_FILE_STORE=true` (3.13+) — no script **e** no terminal para `mlflow ui`.
- `artifact_path` → `name=` (`log_model`).
- skops recusa `sklearn.tree._tree.Tree` (RandomForest) → `skops_trusted_types=["sklearn.tree._tree.Tree"]` ou `serialization_format="pickle"`.
- Stages removidos → alias (`set_registered_model_alias` + `models:/<name>@<alias>`).
- `_get_registered_model` não existe → `get_registered_model(name)`.
- `rm.aliases` é `{alias: version}` (não o inverso).
- `mlruns/` com path de outra máquina → `PermissionError`; apagar e recriar + tracking URI absoluto.
- `mlflow ui` sem `--backend-store-uri` → cria `mlflow.db` vazio na raiz.
- `@challenger` órfão após promoção → `delete_registered_model_alias` após `set_alias`.
- MLflow rejeita `/` e `:` em nome de modelo → usar `-`/`.`/`_`.
- Linhagem é só tão boa quanto o que você loga — logar `acc`/`f1` no run de treino, não só no gate.

### Pydantic v2

- `.dict()` → `.model_dump()`; `class Config` → `model_config = ConfigDict(...)`; não usar ambos na mesma classe.

### FastAPI

- Middleware após start → `RuntimeError: Cannot add middleware after an application has started`. Fix: factory (`build_app`).
- `with TestClient(app)` obrigatório — senão `lifespan` não roda.
- `joblib.load` no handler → ~50–100ms/req; carregar no `lifespan`.
- `uvicorn.run()` no notebook trava o kernel — usar `TestClient` ou thread.

### RAG / ChromaDB

- `collection.count()` para totais — `get(limit=1000)` trunca.
- Embeddings numpy → `got.get("embeddings") or []` quebra (`truth value of an array`); checar `is not None and len>0`.
- Leitura concorrente → lock transitório no SQLite; não modificar `data/chroma_db/`.
- Latência dominada pelo embedding (~99%), não pelo ANN (~5ms) — não trocar de vector store para resolver; investir em embedding/cache/warm-up.

### AgentOps

- Histórico sem limite é O(N²) em tokens — o incidente dos **511M tokens / $14,44/dia**; `max_steps` + Pinned+Window + truncar tool results.
- `except Exception: return "ERROR"` esconde a causa — logar tipo/status.
- `args_hash` é contrato entre módulos — incluir o nome da tool; divergência → `matches=0` silencioso.
- FullHistory ok para runs curtos; problema aparece com 10+ passos/resultados grandes.
- SlidingWindow esquece a pergunta original → PinnedObjective.
- Sumarizar a cada passo dobra o custo → compactar sob gatilho.
- `tool_runner_ext` não limita histórico (`max_historico=False`) → limite no runtime.
- `shell=True` com input do LLM = RCE; SQL injection por f-string; path traversal sem `resolve()+is_relative_to()`; SSRF via `fetch_url`.
- PII redaction: ordem no dict (cartão antes de phone) + boundaries; NER/Presidio para nome/endereço livre.
- Rate limit em memória por processo não funciona em multi-réplica → Redis/DB global.
- OTel SDK conflita (1.44 vs 1.46) → não importar; mapear 1:1; em prod Collector.
- Sampling infla taxa de erro (erros sempre amostrados) — taxa populacional via counter separado.
- Flame view: usar DFS, não sort por depth.
- LLM-as-judge precisa de rubric + referência (ground truth) + saída JSON + calibração humana (kappa). Sem referência, mede "plausibilidade".
- Golden set no treino = gate teatro — holdout antes do fit.
- `pass_rate` com `n` pequeno mente (n=8, 1 falha = 0.875) — ampliar (≥50) antes de decidir.

### FinOps

- `tokens_est_total` do runtime não separa in/out — instrumentar separado; `usage` do provider é a fonte de verdade.
- `len//4` subestima PT-BR/JSON/URL — usar `tiktoken` ou `usage`.
- `usage` não vem no `chat()` do projetão (`llm_factory` retorna só texto) — capturar em `_ext2`.
- Cache de prefixo exige prefixo idêntico no INÍCIO — não interpolar data/`user_id` no topo; mudar system prompt invalida.
- Routing pode piorar — 25% gpt-4o deu +170%; só rotear se o caro resolve o que o barato não resolve.
- Batching só offline (24h) — não se aplica a tempo real.
- Não some percentuais — combinação multiplicativa.
- `mean ± 2σ` falha com caudas longas (PSI de extreme=12 → threshold negativo) — usar quantis (p95/p5).
- `equal_width` explode com distribuições concentradas — usar `quantile`.
- Threshold canônico 0.10 gera 32% de FP neste domínio — calibrar com histórico.
- Health score é lagging — adicionar leading indicators (PSI por feature, trend 3–7d).
- `for:` no Alertmanager é obrigatório (evita fadiga de alerta).
- Labels de alta cardinalidade (`user_id`, `request_id`) são desastre — usar só `model`/`version`.
- MAD pode ter falsos positivos — combinar com explosão (ratio vs 7d > 3).
- Câmbio USD→BRL muda — documentar data/taxa.
- Eval baseline pode estar desatualizada (o `eval_baseline.json` do 06/05 ficou em 0.875 pré-fix do q06; o real ficou 1.0) — reportar "baseline pré-fix" ou regravar.

---

## 7. O que não está aqui

- **Construção de ML clássico** (algoritmos, feature engineering) → EAI_01–06.
- **Construção de LLM/RAG/agentes** (embeddings, chunking strategies, LangChain/LlamaIndex, function calling, MCP) → EAI_07/08/09.
- **Detalhes de cada submódulo** → `AGENT_CONTEXT.md` do submódulo (10 seções).
- **Detalhes de cada projeto** → `Projetos/<projeto>/AGENT_CONTEXT.md` (10 seções) + `README.md` (7 seções).
- **Visão agregada dos 4 projetos** → `Projetos/AGENT_CONTEXT.md` + `Projetos/README.md`.
- **Código do `shared/`** → `shared/*.py` (lido pelos notebooks; não documentado aqui linha a linha).
- **Notebooks completos** (código das células) → os `.ipynb` nos submódulos.
- **Artefatos binários** (`data/**`) → gerados pelos notebooks/projetos; não versionados.
- **Case study `Agente_de_Vendas`** → EAI_09 (read-only para 01/03/04/06/07).
- **Capstone MCP "da vida real"** (observabilidade + evals + FinOps) → depois do EAI_10 (pendência do HANDOFF).

---

## 8. Conexões com outros módulos

### Vem de

| Origem | O que fornece |
|---|---|
| EAI_07 (IA Generativa) | `shared/llm_factory`, RAG (construção), LangChain |
| EAI_08 (AI Engineering) | `shared/` (padrão de setup), structured outputs, workflows vs agentes |
| EAI_09 (Agentes e MCP) | `shared/tool_runner` + `_ext`; `Agente_de_Vendas` como case study |

### Vai para

| Destino | O que consome |
|---|---|
| `Projetos/` | Os 4 projetos (migrados e validados) — aplicação dos 7 submódulos |
| Capstone MCP | `AgentRuntime` + Pinned+Window + `ToolGuard` + `Tracer` + eval contínua + FinOps sobre o MCP real |
| Prática de carreira | MLOps, LLMOps, AgentOps, FinOps (as 4 disciplinas do módulo) |

### Entre submódulos

```text
01 (Fundamentos) ──► 02 (ML_Production) ──► 03 (Monitoramento) ──► 04 (LLMOps)
                         │                        │                     │
                         │                        │                     ▼
                         │                        │               05 (RAG_Production)
                         │                        │                     │
                         │                        ▼                     ▼
                         └──────────────────► 06 (AgentOps) ──► 07 (FinOps)
```

- **01 → 02**: `@champion` do 01 é o modelo servido no 02.
- **01/02 → 03**: o `@champion` do 01/02 é o modelo monitorado no 03.
- **01/03 → 04**: o gate do 01 (pré-deploy) e os thresholds do 03 viram A/B e roteamento no 04.
- **04 → 05**: o cache/routing do 04 vira cache/monitoramento de retrieval no 05.
- **04 → 06**: o incidente dos 511M tokens do 04 é o que o 06 previne (runtime budgets + memória).
- **06 → 07**: o runtime/eval do 06 alimentam o custo e o `pass_rate` do 07.
- **05 → 07**: o custo de embedding/vector store/consulta entra no FinOps.
- **07 → Projetos / Capstone**: FinOps aplicado aos 4 projetos + ao capstone MCP.

### Do EAI_10 para os 4 projetos

| Projeto | Submódulo(s) que aplica |
|---|---|
| 01 Diabetes | 01 (pipeline, MLflow, registry), 02 (FastAPI) |
| 02 Fraudes | 01, 02 (FastAPI stateful), 03 (PSI/KS, monitor), 04 (LLM queue+worker), 06 (opcional — runtime), 07 (custo/insight) |
| 03 Recomendação | 01, 02, 03 (PSI), 04 (`shared/llm_factory`, explicações), 07 (custo) |
| 04 Assistente Técnico | 04 (RAG, LangChain), 05 (RAG em produção — conceitos), 06 (`shared/tool_runner`), 07 (custo) |

---

## 9. FAQ (10+)

**1. Qual a ordem recomendada de estudo?**
01 → 02 → 03 → 04 → 05 → 06 → 07 → Projetos. Cada submódulo consome artefatos do anterior (`@champion`, `mlflow.db`, `toy_sentiment_model.joblib`).

**2. Por que 7 submódulos e não 1 só?**
As disciplinas são distintas (MLOps clássico → serving → monitoramento → LLMOps → RAG → AgentOps → FinOps). Cada uma tem frase-âncora, números próprios e conexões específicas. Juntar seria perder a narrativa.

**3. Onde estão os 30 notebooks?**
4 no 01, 4 no 02, 4 no 03, 5 no 04, 4 no 05, 5 no 06, 4 no 07 = 30 (confirmado no HANDOFF).

**4. Qual o provider LLM default?**
DeepSeek (`deepseek-chat`) via `shared/llm_factory` (controlado por `.env`: `LLM_PROVIDER=deepseek`, `LLM_MODEL=deepseek-chat`, `DEEPSEEK_API_KEY`).

**5. Por que `temperature=0` não é determinístico?**
O sampling residual do backend varia mesmo com `temperature=0`. Reduz variabilidade o suficiente para A/B qualitativo, mas não bit-a-bit. Para robustez, 3–5 rodadas e comparar distribuições.

**6. Por que o EAI_10 usa `shared/` e os projetos 01/02 são self-contained?**
01/02 foram migrados com `Path(__file__)` (simplicidade de deploy); 03/04 usam `shared/bootstrap` (paths centralizados) e `shared/llm_factory` (explicações no 03). Decisão de reuso do EAI_10.

**7. O que é `shared/bootstrap`?**
Descoberta da raiz (`shared/`), `sys.path`, e paths centrais (`get_data_root()`, `get_chroma_path()`, `get_historico_path()`). Uso: `bs.setup()` + `bs.setup_from_file(__file__)` em scripts.

**8. Por que `tool_runner.py` não pode ser modificado?**
É usado por EAI_07/08/09. Estender → criar `_ext2.py` (`tool_runner_ext` é do EAI_09; o `_ext2` é do EAI_10 se precisar). Regra do projeto (HANDOFF).

**9. Qual a diferença entre `tool_runner.py` e `tool_runner_ext.py`?**
`tool_runner.py`: `executar_com_tools`, `ToolRunner` — sem histórico/temperature. `tool_runner_ext.py`: `executar_com_tools_detalhado` — aceita `historico`, `on_tool_result`, `temperature`; retorna `{texto, historico, iteracoes, tools_usadas}`. Nenhum dos dois limita o histórico (`max_historico=False`, `truncates=False`) — o runtime (06/01) limita.

**10. Por que o `eval_baseline.json` do 06 está 0.875?**
É a baseline pré-fix do q06 (o nb 05 não sobrescreve). O `pass_rate` real ficou 1.0 após corrigir a resposta do mock. Reportar "baseline pré-fix" ou regravar.

**11. Qual o KPI de FinOps?**
`custo_por_util = custo_total / (N × pass_rate)` — sempre com `pass_rate` e `n` do golden set. Custo/token e custo/exec são diagnósticos.

**12. Qual a ordem de ataque das alavancas de otimização?**
Modelo (payback 0,8d) → prefix cache (3,7d) → budget/memória (já feito no 06) → semantic cache (9,1d) → routing (calcule) → batching (só offline). Nunca routing 25% gpt-4o sem medir (no teste piorou +170%).

**13. Por que a latência de RAG é ~800 ms?**
~99% é o embedding da query em CPU (ONNX). ANN puro é ~5 ms. Investir em embedding (GPU compatível/modelo menor/cache/warm-up), não em trocar de vector store.

**14. Como evitar o incidente dos 511M tokens?**
Budget no runtime (06/01: `max_steps`, `max_tool_calls`, loop detection, breaker) + memória gerenciada (06/02: Pinned+Window) + truncar tool results + monitorar uso + alerta de anomalia (07/04).

**15. O que é `args_hash` e por que importa?**
`sha8(f"{tool}::{args_json_sort_keys}")` — identifica uma chamada lógica de tool. Contrato entre runtime (06/01) e audit (06/03); divergência quebra a correlação (0 → 8 matches após alinhar). Documente e teste.

**16. Onde estão os 4 projetos?**
`Projetos/01_Diabetes_MLOps/`, `02_Deteccao_Fraudes_MLOps/`, `03_Sistema_Recomendacao_MLOps/`, `04_Assistente_Tecnico_IA/`. Visão agregada em `Projetos/AGENT_CONTEXT.md` + `Projetos/README.md`.

**17. O que ainda falta no EAI_10?**
Capstone MCP "da vida real" (observabilidade + evals + FinOps) — pendência do HANDOFF. Os 30 notebooks + 4 projetos + docs estão fechados.

**18. Como rodar um notebook?**
Da raiz do EAI_10, com `conda activate esp_ai`; abrir o `.ipynb`. O setup canônico (célula 1) localiza `shared/` e carrega `.env`. Não rodar de outra pasta.

**19. Como rodar os projetos?**
Cada projeto tem `README.md` com Setup e Como usar. Os comandos essenciais estão no `Projetos/README.md` (seção 4.2).

**20. Por que `data/chroma_db/` é read-only?**
É o índice do app de chat do projetão (2.351 chunks de 61 `AGENT_CONTEXT.md`). Os notebooks didáticos do 05 leem mas não modificam; testes em `data/rag_ingestion*/` e `data/rag_scaling_test/`.

---

## 10. Tags de Busca

`#eai10` `#mlops` `#llmops` `#agentops` `#finops` `#mlflow` `#fastapi` `#docker` `#model-registry` `#drift-detection` `#psi` `#ks` `#retraining` `#shadow-mode` `#canary` `#prompt-versioning` `#semantic-cache` `#routing` `#ab-testing` `#mcnemar` `#abstention` `#rag-production` `#ingestao-continua` `#incremental` `#ref-count` `#tombstone` `#chromadb` `#hnsw` `#embedding` `#agent-runtime` `#budget` `#loop-detection` `#memoria` `#pinned-objective` `#checkpoint` `#tool-guard` `#path-traversal` `#sql-injection` `#prompt-injection` `#pii-redaction` `#audit-log` `#trace` `#span` `#traceparent` `#sampling` `#llm-as-judge` `#golden-set` `#eval-continua` `#custo-inferencia` `#custo-por-util` `#pass-rate` `#pareto` `#alavancas` `#payback` `#forecast` `#showback` `#chargeback` `#anomalia` `#mad` `#explosao` `#governanca` `#guardrail` `#shared-bootstrap` `#shared-llm-factory` `#shared-tool-runner` `#projetos` `#migracao-eai10` `#511m-tokens` `#gpu-sm50` `#opentelemetry-1-44` `#faiss-numpy2` `#langchain-1x`

---

**Versão**: 1.0 (padrão EAI_10)
**Módulo pai**: —
**Submódulos**: 7 (30 notebooks) · **Projetos**: 4
**Última atualização**: Dezembro 2026
