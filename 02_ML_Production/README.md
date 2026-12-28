# 02 — ML em Produção

> **"Funciona na minha máquina" não é desculpa técnica — é dívida de engenharia.** Este submódulo ensina a colocar o modelo em produção **de verdade**: API tipada, container reproduzível, decisão de serving medida, e registry que escala para o time inteiro.

## Por que este submódulo existe

O `01_Fundamentos_MLOps` te ensinou a **não** deixar modelo ruim entrar em produção (gate de CI/CD). Mas uma vez que ele passou no gate, **como** servi-lo? Como empacotar? Online ou batch? Onde registrar para o time inteiro usar?

Essas são as perguntas que separam "cientista de dados com modelo no notebook" de "engenheiro de ML com modelo em produção". Este submódulo responde com **código que roda** e **números medidos**.

## O que você vai ver

| Notebook | Camada | O que faz | Vem de onde |
|---|---|---|---|
| **01 — API FastAPI** | Serviço | `serve()` do Fundamentos vira endpoint HTTP com validação, health check e batch | `01_Fundamentos_MLOps/01` (a função `serve()`) |
| **02 — Docker** | Empacotamento | API vira container reproduzível (multi-stage, non-root, health check) | `01` (a API) |
| **03 — Batch vs Online** | Arquitetura | Mede saturação de batch, fila assíncrona, ETL noturno | `02` (o container) |
| **04 — Model Registry** | Plataforma | Registry multi-modelo, linhagem, staging vs production, migração Postgres+S3 | `01_Fundamentos_MLOps/03` (o `@champion`) |

**Fio condutor**: o `@champion` do Fundamentos é servido do início ao fim. No nb 01, ele é o modelo da API. No nb 03, ele é o modelo do ETL. No nb 04, ele é o modelo do registry. Mesmo modelo, **3 modos de uso**.

## Setup

### Opção A — ambiente dedicado (recomendado)

Ambientes compartilhados acumulam conflitos (OpenTelemetry, scipy, sklearn). Para este submódulo:

```bash
conda create -n esp_ai_eai10 python=3.11  
conda activate esp_ai_eai10  
pip install -r requirements.txt  
python -m ipykernel install --user --name esp_ai_eai10 --display-name "Python (EAI_10)"  
```

O `requirements.txt` do EAI_10 inclui `fastapi`, `uvicorn[standard]`, `httpx`, `mlflow>=3.0`, `scikit-learn>=1.5`, `scipy>=1.16`, `openai`, `anthropic`, `json-repair`, `tabulate`, `jupyterlab`, `ipykernel`.

**Não instalar `mlflow-skinny`** — quebra o `IS_TRACING_SDK_ONLY`. Ver armadilhas abaixo.

### Opção B — ambiente existente (`esp_ai`)

Se o ambiente **já funciona com MLflow**, siga. Se aparecer `ImportError: IS_TRACING_SDK_ONLY`, veja as armadilhas abaixo.

### Docker (para nb 02)

Docker Desktop **precisa estar rodando** (a baleia verde). O binário `docker.exe` no PATH não basta — o daemon é o motor. Validar:

docker version --format "{{.Server.Version}}"  

### `.env` na raiz do projetão

```env
LLM_PROVIDER=deepseek  
LLM_MODEL=deepseek-chat  
DEEPSEEK_API_KEY=sk-...  
LLM_STRIP_SAFETY=true  
```

## Como usar

**Run All** em cada notebook, na ordem `01 → 02 → 03 → 04`. Cada notebook termina com uma seção **Validação** — me manda o checklist.

**Pré-requisito**: `01_Fundamentos_MLOps` completo (o `@champion` precisa existir em `data/mlflow/mlflow.db`).

**Tempo total estimado**:
- nb 01: ~5-10s (sem LLM)
- nb 02: ~2-5min **se Docker rodando** (build); ~5s se não
- nb 03: ~10-15s (1 chamada de LLM)
- nb 04: ~15-20s (1 chamada de LLM)

## Resultados validados (Windows 11, Python 3.11, Docker 29.7.2)

**Notebook 01 — API FastAPI**:
- Modelo: `@champion v3` (run `89bd1442`).
- Startup: **58-141ms** (varia — `mlflow.load_model` bate no SQLite a cada rebuild).
- Latência end-to-end (TestClient): p50 **11.88ms**, p95 **19.50ms**.
- Latência model-only: p50 **5.19ms**, p95 **9.47ms**.
- Overhead infra: **~6.69ms**.
- Batch speedup: **20.89×** (30 requests single vs 1 batch de 30).
- Validação: `/predict` vazio → 422, `/predict` numérico → 422.
- OpenAPI spec com 3 paths + 7 schemas.

**Notebook 02 — Docker**:
- Build: **272.9s** (primeira vez).
- Imagem: **613 MB** (scipy ~150MB, sklearn ~40MB, base ~130MB, overhead ~170MB).
- Container: `/health` 200, `/predict` 200, `docker ps` mostra `Up (healthy)`.
- `/predict` p50 **41.70ms**, p95 **73.71ms** (Windows WSL2 overhead ~30ms vs TestClient).
- Health check nativo funcionou.

**Notebook 03 — Batch vs Online**:
- Saturação: batch=1 `4.57ms/item` → batch=1024 `0.0298ms/item` = **153× speedup**.
- Fila: 3 jobs (20, 100, 500 items) submetidos, polling até `done`, todos OK.
- Workers 1→2→4: **496 → 365 → 322 items/s** — **scaling NEGATIVO** (GIL + lock).
- Speedup: 2 workers `0.74×`, 4 workers `0.65×` (ideal linear seria 2×/4×).
- ETL noturno: 20 items em `47.6ms` = `420 it/s` (dataset pequeno, `read_csv` domina).
- Insight do LLM: identificou GIL, sugeriu réplicas horizontais.

**Notebook 04 — Model Registry**:
- 3 modelos: `sentiment_classifier` (v1, v2, v3), `iris_classifier` (v1), `fraud-dummy-classifier` (v1).
- Aliases: `@champion`, `@staging`, `@production` → v3; `@archived` → v2.
- `fraud-dummy-classifier` com **7 tags** + descrição obrigatória.
- Linhagem completa: alias → version → run → params → artifacts.
- Insight do LLM: identificou **gap real** (sentiment sem tags, iris sem `data-classification`).

## Armadilhas conhecidas

**Ambiente**:
- **`mlflow-skinny` + `mlflow` no mesmo ambiente** → `ImportError: IS_TRACING_SDK_ONLY`. Fix: `pip uninstall -y mlflow-skinny` + `pip install --force-reinstall --no-deps "mlflow==3.18.0"`.
- **OpenTelemetry misturado** (`1.46.1`, `1.39.0`, `0.67b1`, `0.66b3`) → `ImportError: _MetricsHistogramAdvisory`. Fix: recriar ambiente ou alinhar em `1.45.3` + `0.66b3`.
- **`scipy 1.14` + `sklearn 1.9`** → `ImportError: _promote`. Fix: `pip install --upgrade "scipy>=1.16.0"`.

**FastAPI**:
- **`RuntimeError: Cannot add middleware after app started`** → factory `build_app(with_middleware=...)`.
- **`uvicorn.run()` no notebook** trava o kernel → `TestClient` ou `threading.Thread` + `server.should_exit`.
- **`with TestClient(app) as client:`** é obrigatório (sem `with`, lifespan não roda).
- **`joblib.load` no handler** = desastre silencioso (~50-100ms por req). Carregue no `lifespan`.

**Docker**:
- **Docker Desktop precisa estar rodando** — `docker.exe` no PATH não basta.
- **`subprocess.run(text=True)` em Windows PT-BR** quebra em UTF-8 → `encoding='utf-8', errors='replace'`.
- **Imagem `sklearn+scipy` = 500-700 MB** mesmo com multi-stage (scipy é o vilão).
- **Porta host ocupada** → `docker run` falha silenciosamente.
- **`--workers N` no Docker** ≠ escalonamento horizontal. Cada worker = cópia do modelo.

**Batch vs Online**:
- **`N` threads Python CPU-bound = scaling NEGATIVO** (`0.65-0.74×`). GIL + lock.
- **`queue.Queue` in-process** morre com o processo. Em prod: Redis/RabbitMQ.
- **`predict(lista)` vs loop** = 153× speedup.

**MLflow**:
- **`/` e `:` em nome de modelo** → `Invalid model name`. Fix: `-`, `.` ou `_`.
- **`UntrustedTypesFoundException` com `RandomForest`** → `skops_trusted_types=["sklearn.tree._tree.Tree"]`.
- **`_get_registered_model` removido** → `get_registered_model(name)`.
- **`rm.aliases` é `{alias: version}`** (não o inverso) → `setdefault(...).append(...)`.
- **`artifact_path` deprecated** → `name="model"`.
- **`@challenger` órfão** → `delete_registered_model_alias` após promoção.
- **`@archived` não é mágico** → serving deve consumir `@production`, não `@archived`-filtered.

**Conceitual**:
- **Linhagem é só tão boa quanto o que você loga** — o `challenger_bom_bigramas` do Fundamentos logou params mas **não** `acc`/`f1`. Resultado: `metrics={}` na linhagem. **Fix**: logar métricas no run de treino, não só no run do gate.

## O que vem depois

- **`03_Monitoramento_ML`** — latências do container viram métricas de drift; `X-Request-ID` vira trace; gate do nb 04 vira trigger de retraining.
- **`04_LLMOps`** — padrão FastAPI + Docker aplicado a LLM; header-based routing para A/B.
- **`05_RAG_Production`** — serving de RAG com o mesmo padrão (container + registry).
- **`06_AgentOps`** — fila assíncrona (`POST /jobs`) aplicada a agentes; `X-Request-ID` vira trace.
- **`07_FinOps_e_Custos`** — `docker history` para custo de imagem; throughput para custo por inferência.
- **Capstone (MCP "da vida real")** — todo o padrão de serving + container + registry.

---

**Versão**: 1.0 · **Última atualização**: 2026-12-09

---