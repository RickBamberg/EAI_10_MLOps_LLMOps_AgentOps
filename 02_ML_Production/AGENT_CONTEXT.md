# AGENT_CONTEXT — 02_ML_Production

## 1. Resumo Executivo

Este submódulo ensina a **colocar o modelo em produção de verdade** — não só na sua máquina. Cobre os 4 pilares de serving: **API tipada** (FastAPI), **empacotamento reproduzível** (Docker), **decisão de arquitetura** (online/batch/híbrido) e **registry de produção** (Postgres + S3 + multi-time).

**Frase-âncora**: *"Funciona na minha máquina" não é desculpa técnica — é dívida de engenharia.* O nb 01 expõe o problema (o `serve()` do Fundamentos não tinha validação, health check nem startup hook). Os nb 02–04 constroem a solução: container reproduzível, decisão de serving medida, e registry que escala para o time inteiro.

**Pré-requisito real**: `01_Fundamentos_MLOps` completo (o `@champion` do nb 03 do Fundamentos é o modelo servido aqui).

**Números-chave validados no ambiente Windows/Python 3.11/Docker 29.7.2**:
- API FastAPI: overhead TestClient `6.69ms`, batch speedup `20.89×`, uvicorn HTTP real funciona.
- Docker: build `272.9s`, imagem `613 MB`, container p50 `41.70ms` (Windows WSL2 overhead ~30ms).
- Batch vs online: `153×` de speedup batch puro (`4.57ms` → `0.0298ms/item`), scaling **negativo** com workers (`0.74×` com 2 threads, `0.65×` com 4 — GIL).
- Registry: 3 modelos (`sentiment_classifier` v3, `iris_classifier` v1, `fraud-dummy-classifier` v1), aliases múltiplos (`@champion`, `@staging`, `@production`, `@archived`).

## 2. Estrutura de Arquivos

02_ML_Production/  
├── AGENT_CONTEXT.md ← este arquivo  
├── README.md ← pitch + como usar  
├── 01_api_com_fastapi.ipynb ← 22 células  
├── 02_docker_para_ml.ipynb ← 22 células  
├── 03_batch_vs_online.ipynb ← 19 células  
└── 04_model_registry.ipynb ← 22 células  

**Artefatos gerados (fora do submódulo, em `data/`)**:
- `data/docker_build/` — build context do container (Dockerfile, `.dockerignore`, `sentiment_api.py`, `model.joblib`, `docker-compose.yml`)
- `data/etl_output.csv` — saída do ETL noturno do nb 03
- `data/mlflow/mlflow.db` — registry local (compartilhado com Fundamentos e consumido pelo serving)
- Imagem `eai10/sentiment-api:1.0.0` (613 MB, local no Docker)

## 3. Glossário PT/EN

| PT | EN | Definição curta |
|---|---|---|
| Endpoint | Endpoint | URL + método HTTP que executa uma função |
| Contrato | Contract | Schema de request/response (Pydantic) |
| Startup / Shutdown | Lifespan | Hook que roda uma vez no boot/desligamento do servidor |
| Health check | Health check | Endpoint `/health` que diz se o container está pronto |
| Middleware | Middleware | Função que intercepta request/response antes/depois do handler |
| Container | Container | Processo isolado com filesystem e rede próprios |
| Imagem | Image | Artefato imutável que define o container (camadas de FS) |
| Camada | Layer | Cada `RUN`/`COPY` do Dockerfile — cacheada por hash |
| Multi-stage build | Multi-stage | Separar builder (com compiladores) de runtime (enxuto) |
| Non-root | Non-root user | Container roda com UID != 0 (segurança) |
| Registry | Model Registry | Catálogo centralizado de modelos versionados |
| Alias | Alias | Nome simbólico (`@champion`) que aponta para uma versão |
| Linhagem | Lineage | Cadeia rastreável: alias → versão → run → params → artifacts |
| Namespace | Namespace | Prefixo no nome (`fraud-`/`recsys-`) que identifica time/domínio |
| Online | Online serving | Serving síncrono, latência sub-segundo |
| Batch | Batch processing | Processamento offline em lote (ETL noturno) |
| Híbrido | Async job | Fila + worker + polling (`202 Accepted`) |
| GIL | Global Interpreter Lock | Lock do Python que serializa threads em CPU-bound |
| Saturação | Saturation | Ponto onde aumentar batch não reduz mais `ms/item` |

## 4. Padrões do Submódulo

**Setup canônico de notebook** (idêntico em todos os 4):
- Localiza raiz subindo a árvore até achar `shared/`.
- `bs.setup()` + `load_dotenv()`.
- Importa `chat` e `get_provider_info` de `shared.llm_factory`.
- Imprime `Provider/Modelo/Strip` na primeira célula executável.

**Fallback em cascata** (`load_model_com_fallback`):
1. **MLflow `@champion`** (padrão de produção, se `data/mlflow/mlflow.db` existe).
2. **`data/toy_sentiment_model.joblib`** (local, do Fundamentos).
3. **Treino fresh** (sempre funciona, gasta ~10ms de CPU no boot).

Isso garante que **nenhum notebook quebra** por falta de artefato de submódulo anterior — só degrada com aviso.

**Docker opcional, nunca bloqueante**:
- nb 02 tem `check_docker()` que retorna `{installed, running, version, error}` sem levantar exceção.
- Células de build/run checam `DOCKER["running"]` e pulam com `⏭` se indisponível.
- O aprendizado teórico (Dockerfile comentado, `.dockerignore`, comparação) é entregue mesmo sem daemon rodando.

**App factory** (`build_app(with_middleware=...)`):
- nb 01 refatora para factory porque `RuntimeError: Cannot add middleware after an application has started`.
- Testes unitários usam `build_app(with_middleware=False)` — mais rápido, menos ruído.
- Produção usa `build_app(with_middleware=True)`.

**`temperature=0.2`** em geração de **insight** (não há `temperature=0` porque nb 02 e 04 não chamam LLM; nb 01 e 03 usam apenas para insight diagnóstico).

**LLM recebe `resumo + amostra`, nunca dump**: consistente com Fundamentos. nb 03 (resumo de saturação/throughput/ETL + 3 amostras) e nb 04 (resumo de registry curado) seguem o padrão.

**Entrega célula por célula** — markdown + python, nunca `.ipynb` em JSON.

## 5. Notebooks — Contexto Detalhado (com números reais)

### 5.1. `01_api_com_fastapi.ipynb` (22 células)

**Objetivo**: transformar o `serve(texto) → dict` do Fundamentos em endpoint HTTP de produção.

**O que faz**:
- Carrega `@champion` do MLflow (fallback joblib, fallback fresh).
- Define schemas Pydantic: `ReviewRequest`, `ReviewResponse`, `BatchRequest`, `BatchResponse`, `HealthResponse`.
- Cria FastAPI app via `build_app()` factory (middleware + exception handlers).
- `lifespan` carrega modelo no startup, libera no shutdown.
- Testa com `TestClient` (single, batch, 422 em inputs inválidos).
- Mede latência end-to-end vs model-only.
- Middleware `X-Request-ID` + `X-Elapsed-Ms`.
- Sobe `uvicorn` em thread e testa via HTTP real (`httpx`).
- Inspeciona `/openapi.json`.

**Números reais**:
- Modelo carregado: `@champion v3` (run `89bd1442`).
- Startup: **58.2ms, 93.0ms, 85.4ms, 78.8ms, 69.1ms, 141.4ms** (varia — `mlflow.sklearn.load_model` bate no SQLite a cada rebuild da app).
- Latência end-to-end (TestClient): p50 **11.88ms**, p95 **19.50ms**.
- Latência model-only: p50 **5.19ms**, p95 **9.47ms**.
- Overhead infra: **~6.69ms** (HTTP + Pydantic + TestClient).
- Batch speedup: **20.89×** (30 requests single: 400.6ms vs 1 batch de 30: 19.2ms).
- `/predict` texto vazio → **422** ("String should have at least 1 character").
- `/predict` texto=123 → **422** ("Input should be a valid string").

**O que o leitor aprende**: `lifespan` vs handler (50× de latência), Pydantic como contrato executável, `with TestClient(app) as client:` (o `with` é obrigatório), middleware é construção (não runtime), `predict(lista)` vs loop.

### 5.2. `02_docker_para_ml.ipynb` (22 células)

**Objetivo**: empacotar a API em container reproduzível com multi-stage, non-root e health check.

**O que faz**:
- Verifica Docker (installed/running) com fallback não-bloqueante.
- Cria `data/docker_build/` com: `Dockerfile`, `.dockerignore`, `sentiment_api.py`, `model.joblib`, `requirements.txt`, `docker-compose.yml`.
- Dockerfile **multi-stage** (builder + runtime), non-root, `HEALTHCHECK`, cache de camadas otimizado.
- Executa `docker build`, inspeciona `docker images` e `docker history`.
- Executa `docker run`, testa `/health` e `/predict` (10 req), mede latência real.
- Para o container, mede shutdown do lifespan.

**Números reais (Docker 29.7.2, Windows 11, WSL2)**:
- Build: **272.9s** (primeira vez, com download de `python:3.11-slim` + wheels).
- Imagem final: **613 MB** (scipy ~150MB, sklearn ~40MB, numpy ~50MB, base ~130MB, overhead ~170MB).
- Camadas top: `COPY /install /usr/local` = **330MB** (as deps Python).
- Container: `/health` `{status: "ok", model_loaded: true, model_version: "container-run-1"}`.
- `/predict` p50 **41.70ms**, p95 **73.71ms** (vs TestClient `~12ms` — overhead WSL2 ~30ms).
- `docker ps`: `Up (healthy)`.
- Health check nativo (`HEALTHCHECK --interval=30s`) funcionou.

**O que o leitor aprende**: multi-stage + `--prefix=/install` reduz ~250MB, `--no-cache-dir` no pip é obrigatório, Alpine+scipy = build de 10-30min (usar `slim`), `USER app` limita dano, `HEALTHCHECK --start-period` evita falso unhealthy no boot, `--workers N` no Docker ≠ escalonamento horizontal.

### 5.3. `03_batch_vs_online.ipynb` (19 células)

**Objetivo**: medir quando online, batch e híbrido compensam — e mostrar que "os 3 coexistem" em produção.

**O que faz**:
- Mede saturação de batch (1, 4, 16, 64, 256, 1024).
- Constrói fila in-process (`queue.Queue` + `threading.Thread`) que simula Celery/RQ.
- Endpoints `POST /jobs` (202) → `GET /jobs/{id}` (polling) → `GET /jobs` (list).
- Testa com `TestClient`: 3 jobs (20, 100, 500 reviews), polling até done.
- Mede throughput com 1, 2, 4 workers na mesma fila (300 jobs de 5 items).
- Executa ETL noturno com `pandas.read_csv(chunksize=64)`.
- Gera insight via LLM (resumo de saturação/throughput/ETL + 3 amostras).

**Números reais**:
- Saturação: batch=1 `4.57ms/item` → batch=1024 `0.0298ms/item` = **153× speedup**.
- Ganho relativo cai de **+81.7%** (4→16) para **+47.6%** (256→1024) — saturação visível.
- Fila: 3 jobs submetidos (202), todos `done` em <0.1s cada.
- Workers 1→2→4: **496 → 365 → 322 items/s** — **scaling NEGATIVO** (GIL + lock contention).
- Speedup: 2 workers `0.74×`, 4 workers `0.65×` (ideal linear seria `2×` e `4×`).
- ETL noturno: 20 items em `47.6ms` = `420 it/s` (dataset pequeno, `read_csv` domina).
- Insight do LLM: identificou GIL como causa da degradação, sugeriu réplicas horizontais (containers) em vez de threads.

**O que o leitor aprende**: `predict(lista)` = 153× speedup, `N` threads Python CPU-bound ≈ `0.65-0.74×` (GIL), `202 Accepted` + polling é o padrão do híbrido, `read_csv(chunksize=N)` para volume, os 3 modos coexistem em produção.

### 5.4. `04_model_registry.ipynb` (22 células)

**Objetivo**: levar o `@champion` local para um registry de produção — multi-modelo, linhagem, staging vs production, convenções multi-time, migração Postgres+S3.

**O que faz**:
- Registra **segundo modelo** (`iris_classifier`) — RandomForest, precisa `skops_trusted_types`.
- Função `lineage()` puxa alias → version → run → params → artifacts.
- **3 padrões de staging vs production** (aliases, modelos separados, servidores separados) com trade-offs.
- Explora `search_registered_models` e `search_model_versions` com filtros.
- **Soft archive** via `@archived` + tags (`archived_reason`, `archived_by`).
- Registra **terceiro modelo** (`fraud-dummy-classifier`) com **7 tags obrigatórias** + descrição.
- Comandos de migração para Postgres+S3 impressos (com `docker-compose.yml` completo).
- Gera insight via LLM (resumo de registry + 3 amostras).

**Números reais**:
- 3 modelos registrados: `sentiment_classifier` (v1, v2, v3), `iris_classifier` (v1), `fraud-dummy-classifier` (v1).
- `sentiment_classifier` com **3 aliases** apontando para v3: `@champion`, `@staging`, `@production`.
- `@archived → v2` (challenger_ruim do Fundamentos).
- Linhagem de sentiment: `params={modelo, C, ngram_range, dataset_hash}`, `metrics={}` ← **lição: linhagem é só tão boa quanto o que você loga**.
- `fraud-dummy-classifier` com 7 tags: `team`, `owner`, `cost-center`, `slack-channel`, `oncall`, `data-classification`, `sla-p95-ms`.
- Insight do LLM: identificou que `sentiment_classifier` **não tem nenhuma tag** (gap real) e `iris_classifier` falta `data-classification` e `slack-channel`. Sugeriu hook de CI + job periódico.

**O que o leitor aprende**: MLflow 3.x rejeita `/` em nome de modelo (usar `-`/`.`/`_`), `rm.aliases` é `{alias: version}` (não o inverso), `@archived` é semântica (não esconde), `skops_trusted_types` para RandomForest, `psycopg2` + `gunicorn` no servidor Postgres, `MLFLOW_TRACKING_URI` do `.env` é lido automaticamente.

## 6. Erros Comuns / Armadilhas (todas vivenciadas)

**FastAPI**:

**#1 — `RuntimeError: Cannot add middleware after an application has started`**
- Sintoma: `@app.middleware("http")` falha se `TestClient(app)` já rodou antes.
- Causa: Starlette monta o middleware stack na **primeira requisição**. Middleware é construção, não runtime.
- Fix: refatorar para **factory** (`build_app(with_middleware=True)`). O notebook 01 faz isso em C12.

**#2 — `uvicorn.run()` no notebook trava o kernel**
- Sintoma: célula fica em `[*]` para sempre.
- Fix: `TestClient` (in-process) ou `threading.Thread` + `server.should_exit` (nb 01 C16).

**#3 — `with TestClient(app) as client:` é obrigatório**
- Sintoma: `/health` retorna `model_loaded: false`, `/predict` retorna 503.
- Causa: sem `with`, o `lifespan` **não roda** — `_state["model"]` fica `None`.
- Fix: sempre `with`.

**#4 — `joblib.load` no handler = desastre silencioso**
- Sintoma: funciona em teste (1 req), derrete em prod (10 req/s).
- Custo: **~50-100ms por request** vs **~1-2ms** se carregado no startup.
- Fix: carregar no `lifespan`, não no handler.

**Docker**:

**#5 — Docker Desktop precisa estar RODANDO**
- Sintoma: `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`.
- Causa: `docker.exe` no PATH ≠ daemon rodando. O binário é o cliente; o daemon é o motor.
- Fix: abrir Docker Desktop, esperar a baleia ficar verde, validar `docker version --format "{{.Server.Version}}"`.

**#6 — `subprocess.run(text=True)` quebra em Windows PT-BR**
- Sintoma: `UnicodeDecodeError: 'charmap' codec can't decode byte 0x81`.
- Causa: `text=True` usa encoding do sistema (`cp1252`); Docker emite UTF-8 (`─`, 🔨).
- Fix: `subprocess.run(..., text=True, encoding='utf-8', errors='replace')`.
- **Nota**: build funciona; só o output capturado fica truncado.

**#7 — Imagem `sklearn+scipy` = 500-700 MB mesmo com multi-stage**
- Causa: `scipy` (~150MB) tem LAPACK/BLAS pré-compilados. `scikit-learn` (~40MB) + `numpy` (~50MB) idem.
- Não é bug — é o custo do ecossistema científico.
- Para reduzir: `--no-deps` + instalar só `numpy/scipy/joblib/threadpoolctl`, ou usar wheels musllinux (raro).

**#8 — Porta do host ocupada → `docker run` falha**
- Sintoma: `docker run -p 8000:8000` falha silenciosamente se `:8000` do host já está em uso.
- Fix: verificar `netstat -ano | findstr :8000` (Windows) antes. O nb 02 usa porta 8002 por padrão.

**#9 — `--workers N` no Docker ≠ escalonamento horizontal**
- Causa: cada worker é processo separado com cópia própria do modelo. `--workers 4` com modelo de 1GB = 4GB RAM.
- Fix: **1 worker por container** + **N réplicas** via orquestrador (K8s `replicas`, Docker Compose `deploy.replicas`).

**Batch vs Online**:

**#10 — `model.predict(lista)` vs loop manual**
- `model.predict([x])` em loop para N items paga fixed cost N vezes.
- `model.predict(lista)` paga fixed cost 1 vez. Speedup **153×** (medido).
- **Sempre** prefira `predict(lista)`.

**#11 — `N` threads Python CPU-bound = scaling NEGATIVO**
- Sintoma: 2 workers `0.74×`, 4 workers `0.65×` (não `2×`/`4×`).
- Causa: GIL serializa bytecode Python + `threading.Lock` no dict de jobs cria contenção.
- Fix: `ProcessPoolExecutor` (multiprocessing) ou **réplicas de container** (processos separados, GIL separado).

**#12 — `queue.Queue` in-process morre com o processo**
- Em produção: **Redis/RabbitMQ** + worker persistente. Estado em DB (não em RAM).
- O modelo mental (fila + worker + estado) é idêntico; a infraestrutura é diferente.

**Model Registry**:

**#13 — MLflow rejeita `/` e `:` em nome de modelo**
- Sintoma: `MlflowException: Invalid model name 'fraud/dummy-classifier'. Names cannot contain '/' or ':'`.
- Fix: usar **hífen** (`fraud-dummy-classifier`), **ponto** (`fraud.dummy.classifier`) ou **underscore** (`fraud_dummy_classifier`).

**#14 — `UntrustedTypesFoundException` com `skops` (MLflow 3.x)**
- Sintoma: `Untrusted types found in the file: ['sklearn.tree._tree.Tree']` ao `log_model(RandomForest)`.
- Causa: MLflow 3.x usa `skops` por padrão; árvores de decisão contêm tipo não confiável.
- Fix: `mlflow.sklearn.log_model(modelo, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])`.

**#15 — `MlflowClient._get_registered_model` não existe no 3.x**
- Fix: `client.get_registered_model(name)` (público).

**#16 — `rm.aliases` é `{alias_name: version_str}`**
- Iterar com `setdefault(...).append(...)`, **não** com dict comprehension (sobrescreve).

**#17 — `@challenger` órfão após promoção**
- Fix: `client.delete_registered_model_alias(name, "challenger")` após `set_alias(..., "champion", ...)`.

**#18 — `@archived` não é mágico**
- O MLflow **não esconde** versões `@archived`. Quem consome (serving, dashboards) precisa filtrar.
- Serving deve consumir `@production`, nunca `@archived`-filtered.

**#19 — `get_latest_versions(stages=[...])` está deprecated**
- Fix: `get_model_version_by_alias(name, alias)`.

**#20 — `mlflow server --backend-store-uri postgresql://` exige `psycopg2`**
- Fix: `pip install psycopg2-binary` no **servidor** (não no cliente).

**#21 — `mlflow server --workers > 1` exige `gunicorn`**
- Fix: `pip install gunicorn`.

**#22 — `--default-artifact-root s3://...` exige credenciais no CLIENTE**
- Cliente faz upload direto para S3. Sem `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`, upload falha.
- Alternativa: `--serve-artifacts` (proxy pelo servidor) — trade-off de rede.

**#23 — `MLFLOW_TRACKING_URI` do `.env` é lido automaticamente**
- Se você **também** chamar `mlflow.set_tracking_uri("...")`, o segundo sobrescreve. Em produção, deixe o `.env` mandar.

**#24 — `artifact_path` posicional deprecated no MLflow 3.x**
- Fix: `mlflow.sklearn.log_model(modelo, name="model")` (sem `artifact_path=`).

**#25 — Linhagem é só tão boa quanto o que você loga**
- O `challenger_bom_bigramas` do Fundamentos logou params e modelo, mas **não** `acc`/`f1`. Resultado: `metrics={}` na linhagem.
- **Fix**: logar `acc`, `f1` no run de treino, não só no run do gate.

## 7. O que não está aqui

- **Drift formal (PSI, KS, Evidently), dashboards, triggers de retraining** → `03_Monitoramento_ML/`
- **Versionamento de prompt com golden set, cache semântico, A/B contínuo, roteamento** → `04_LLMOps/`
- **RAG em produção, ingestão contínua, escalabilidade vetorial** → `05_RAG_Production/`
- **Observabilidade de agente, traces, memória, permissões, evals contínuas** → `06_AgentOps/`
- **Custo por token, cost-per-useful-agent, otimização** → `07_FinOps_e_Custos/`
- **CI/CD completo com GitHub Actions** → coberto em `01_Fundamentos_MLOps/04_ci_cd_para_ml`
- **MLflow server em produção (com auth, backup, DNS, TLS)** → exercício de infra; o nb 04 dá os comandos
- **Kubernetes** → mencionado (réplicas, health checks), não exercitado

## 8. Conexões com outros módulos

**Vem de**:

| Origem | O que fornece |
|---|---|
| `01_Fundamentos_MLOps/01` | Função `serve()` e modelo toy |
| `01_Fundamentos_MLOps/03` | `@champion` no MLflow (v3, do CI/CD) |
| `01_Fundamentos_MLOps/04` | Gate que promove `@champion` |
| EAI_09 (`Agente_de_Vendas`) | Padrão de empacotamento (`app.py`/`api.py`, `mcp_servers/`) |

**Vai para**:

| Destino | O que consome |
|---|---|
| `03_Monitoramento_ML/01_drift_detection` | Latências do container + traces como métricas de drift |
| `03_Monitoramento_ML/04_retraining_triggers` | Gate do nb 04 como trigger (online + batch) |
| `04_LLMOps/05_deploy_llm_app` | Padrão FastAPI + Docker aplicado a LLM |
| `04_LLMOps/03_roteamento_em_producao` | Header-based routing (usar `X-Model-Version` para A/B) |
| `06_AgentOps/01_agent_runtime` | Fila assíncrona (`POST /jobs`) aplicada a agentes |
| `06_AgentOps/04_traces_de_execucao` | `X-Request-ID` vira trace de agente |
| `07_FinOps_e_Custos` | `docker history` para custo de imagem; throughput para custo por inferência |
| Capstone (MCP "da vida real") | Todo o padrão de serving + container + registry |

**Como usar `Agente_de_Vendas` como case study**:

| Notebook | Como usar |
|---|---|
| `01_api_com_fastapi` | `app.py` e `api.py` como referência do mesmo padrão |
| `02_docker_para_ml` | `mcp_servers/` como exemplo de empacotamento de dependência |
| `03_batch_vs_online` | `avaliacao_do_agente.ipynb` (13 perguntas, batch) vs uso online |
| `04_model_registry` | `SYSTEM_PROMPT` versionado como analogia de alias |

## 9. FAQ

**P1. Por que `uvicorn --workers 1` no container em vez de `--workers 4`?**
Porque o escalonamento deve ser **horizontal** (mais containers), não vertical (mais workers no mesmo container). Cada worker é processo separado com **cópia própria** do modelo. 4 workers com modelo de 1GB = 4GB RAM. Melhor: 1 worker por container, `N` réplicas via orquestrador (K8s `replicas`, Docker Compose `deploy.replicas`).

**P2. Por que a imagem sai 613MB se eu usei multi-stage?**
Porque `scipy` sozinho tem ~150MB de LAPACK/BLAS pré-compilados. `scikit-learn` ~40MB. `numpy` ~50MB. A base `python:3.11-slim` ~130MB. Overhead de camadas ~170MB. Multi-stage removeu `build-essential` (~250MB), mas as deps científicas são intrinsecamente grandes. **613MB é aceitável** para ML.

**P3. Por que o container p50 é 41ms e o TestClient é 12ms?**
Porque o Docker Desktop no Windows usa VM WSL2. Cada request `localhost:8002` faz hop **Windows → WSL2 → container → volta** = ~30ms de overhead. Em Linux nativo, seria ~8-12ms.

**P4. Por que 4 workers deu 0.65× do throughput de 1 worker?**
Porque `TF-IDF + LogReg` é CPU-bound e o GIL serializa bytecode Python. Adicionar threads **piora** por causa de: context switch, contenção no `threading.Lock` do dict de jobs, e GIL. Para escalar: `ProcessPoolExecutor` (multiprocessing) ou réplicas de container.

**P5. Batch de 1024 é sempre melhor que batch de 64?**
Não. A saturação vem quando `ms/item` para de cair. Para `TF-IDF + LogReg`, `batch=64` já está perto do assíntota (`0.24ms/item`). `batch=1024` melhora para `0.03ms/item`, mas usa 16× mais RAM. **Sweet spot**: 64-256 para batch, 1 para online. Meça o seu.

**P6. Por que o ETL noturno deu 420 it/s mas o batch puro deu 33.524 it/s?**
Porque o dataset tem **20 linhas**. O `read_csv` + `to_csv` dominam (~40ms), e o `predict` de 20 items é ~1ms. Com 1M itens, o ETL seria ~25-30k it/s (mesmo do batch puro).

**P7. Preciso de Redis/RabbitMQ para o padrão híbrido em produção?**
Sim. `queue.Queue` in-process morre com o processo — jobs `pending`/`running` somem no restart. Em produção: Redis/RabbitMQ (fila) + worker persistente (Celery/RQ/arq) + DB de jobs (SQL). O modelo mental é idêntico; a infraestrutura é diferente.

**P8. Por que `@archived` não esconde versões automaticamente?**
Porque o MLflow trata `@archived` como **semântica**, não **comportamento**. Quem consome a API precisa filtrar. É por isso que o serving deve consumir `@production` (nunca `@archived`-filtered). Se você quer delete real, use `delete_model_version` (irreversível).

**P9. Quando usar `@champion` vs `@production`?**
Convenção. O EAI_10 usa `@champion` (mais simples). Produção canônica usa `@staging` + `@production` (`@champion` vira alias de compatibilidade). O nb 04 mostra as 3 convenções.

**P10. Por que `fraud-dummy-classifier` tem hífen e `fraud/dummy` não funciona?**
MLflow 3.x rejeita `/` e `:` em nome de modelo (`_validate_model_name`). Convenção: hífen (`fraud-dummy`), ponto (`fraud.dummy`) ou underscore (`fraud_dummy`). Para queries por time, use **tags** (`tags.team = 'ml-fraude'`), não `LIKE 'fraud-%'` (captura falsos positivos).

**P11. O que é `skops_trusted_types`?**
MLflow 3.x usa `skops` (formato seguro) por padrão para `sklearn`. Modelos com árvores (`RandomForest`, `XGBoost`) contêm `sklearn.tree._tree.Tree`, que não é confiável por padrão (risco de segfault em arquivo malicioso). Para autorizar: `skops_trusted_types=["sklearn.tree._tree.Tree"]`.

**P12. Por que o startup do modelo varia 58-141ms entre células?**
Porque `mlflow.sklearn.load_model` bate no SQLite + filesystem a cada rebuild da app. Não tem cache. Em produção real, você carrega **uma vez por worker no boot** — aceitável. Mas você **não** quer reiniciar workers a cada deploy.

**P13. Preciso de `--reload` no uvicorn em dev?**
Sim, mas **nunca em produção**. `--reload` recarrega o modelo a cada mudança de arquivo (consome CPU). Em prod, mate o processo. Além disso, `--reload` não funciona com `--workers > 1`.

**P14. Como migrar o SQLite local para Postgres em produção?**
4 passos: (1) provisionar Postgres + S3 (MinIO para dev); (2) rodar `mlflow server --backend-store-uri postgresql://... --default-artifact-root s3://...`; (3) configurar `MLFLOW_TRACKING_URI` no `.env` do cliente; (4) **o código do cliente não muda**. O nb 04 C14 mostra o `docker-compose.yml` completo.

**P15. `accuracy=1.0` no Iris — é overfitting?**
Sim, mas é **proposital**. O dataset Iris é trivial (150 linhas, 4 features, 3 classes bem separadas). O objetivo do nb 04 não é a **qualidade** do modelo, é o **registry multi-modelo**. Em projeto real, `acc<1.0` é normal.

## 10. Tags de Busca

`fastapi` `pydantic` `lifespan` `middleware` `testclient` `openapi` `uvicorn` `docker` `dockerfile` `multi-stage-build` `docker-compose` `healthcheck` `non-root` `slim` `alpine` `skops` `skops-trusted-types` `batch-vs-online` `etl` `queue` `celery` `gil` `process-pool` `thread-pool` `saturation` `throughput` `model-registry` `alias` `champion` `staging` `production` `archived` `lineage` `namespace` `multi-time` `postgres` `s3` `minio` `mlflow-server` `psycopg2` `gunicorn` `docker-desktop` `wsl2` `utf-8` `cp1252`

---

**Versão**: 1.0
**Módulo pai**: EAI_10_MLOps_LLMOps_AgentOps
**Submódulo**: 02_ML_Production
**Última atualização**: 2026-12-09

---