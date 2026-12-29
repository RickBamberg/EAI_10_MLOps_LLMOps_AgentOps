## 🛒 03_Sistema_Recomendacao_MLOps — Recomendação com MLOps

Sistema de recomendação de produtos sobre o banco relacional `DBVendas.db` (18.400 clientes, 212 produtos, 100.000 transações; **read-only**), com três versões (v1 popularidade, v2 ALS, v3 híbrido + LLM), MLflow em SQLite, monitoramento de drift por PSI, dashboard Streamlit e explicações em linguagem natural via `shared/llm_factory` (DeepSeek).

A pergunta que guia o projeto: **quando o sinal de comportamento é fraco, como recomendar e como explicar?** A base sintética tem lift ~1,0 (sem co-compra real); o v2 (CF) agrupa por preço, o v3 combina conteúdo (TF-IDF) + CF + pós-processamento + LLM.

---

## 1. Pitch

Recomendar produtos para clientes usando 3 versões comparáveis: baseline por popularidade (v1), Collaborative Filtering via ALS (v2) e híbrido CF + content-based com pós-processamento (filtro/dedupe/diversificação) e explicação via LLM (v3). Avaliação com split temporal (última compra no teste) no MLflow SQLite; monitoramento de drift por PSI; dashboard Streamlit com export Excel.

---

## 2. O que você vai ver

| Componente | Arquivo | O que faz |
|---|---|---|
| Dados | `core/data_loader.py` | Query em `DBVendas.db` (SQLite read-only) → `cliente_id, produto_id, produto_nome, categoria, data_compra, valor` |
| Schemas | `core/schemas.py` | Pydantic v2: `RecommendationRequest/Item/Response` |
| v1 Popularidade | `models/v1_popularity.py` | Top-k por valor total (global ou por categoria); fallback de cold-start |
| v2 ALS | `models/v2_collaborative.py` | `implicit.als.AlternatingLeastSquares`; confiança `1 + 40 * valor/valor_max` |
| v3 Híbrido | `models/v3_hybrid.py` | `peso_cf * CF_norm + (1-peso_cf) * TF-IDF_norm` |
| API agregadora | `api/app.py` | Monta `/v1`, `/v2`, `/v3`, `/health`, `/model-info` |
| API v3 | `api/v3/main.py` | Pós-processamento (filtro, dedupe, `MAX_POR_CATEGORIA=2`, fallback) + LLM |
| LLM | `llm/deepseek_client.py`, `llm/explainer.py` | Wrapper sobre `shared.llm_factory.chat()`; paralelismo 5; fallback por regra |
| Treino/Avaliação | `mlflow_tracking/train.py` | Split temporal; precision@5, recall@5, coverage; MLflow SQLite |
| Drift | `monitoring/drift.py` | PSI sobre distribuição de categorias |
| Dashboard | `dashboard/app.py` | Streamlit: consulta, histórico, recomendações, explicação LLM, export Excel |
| QA comparativo | `scripts/comparar_versoes.py` | Bate nas 3 versões e imprime tabela |
| Diagnósticos | `notebooks/01..03` | Esparsidade, diagnóstico v2, lift da base |
| Docker | `docker/Dockerfile` | Build context = raiz do EAI_10 (inclui `shared/`); `api.app:app` |

---

## 3. Setup

```powershell
conda activate esp_ai
cd EAI_10_MLOps_LLMOps_AgentOps\Projetos\03_Sistema_Recomendacao_MLOps

pip install -r requirements.txt
```

Crie o `.env` (na raiz do EAI_10 ou do 03 — **não commitar**):

```text
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
```

> Sem `LLM_PROVIDER=deepseek`, o `shared/llm_factory` tenta `ollama` (localhost) e falha → explicações caem no fallback por regra (a API não quebra).

- **Banco**: `data/DBVendas.db` (compartilhado; read-only).
- **MLflow**: `data/mlflow.db` (SQLite).

---

## 4. Como usar

### 4.1 Avaliar e logar no MLflow

```powershell
python mlflow_tracking\train.py
```

Gera runs `v1_popularidade` e `v2_als` no experiment `Recomendacao_MLOps` em `data/mlflow.db`.

### 4.2 Ver o MLflow UI

```powershell
mlflow ui --backend-store-uri "sqlite:///data/mlflow.db"
# → http://127.0.0.1:5000
```

> Sem `--backend-store-uri`, o UI cria um `mlflow.db` vazio na raiz (e mostra só `Default`). Sempre passe o URI.

### 4.3 Subir a API agregadora (recomendado)

```powershell
uvicorn api.app:app --reload
# → http://127.0.0.1:8000/docs
```

Startup ~10–15 s (importa os 3 routers; v2/v3 fazem fit do ALS).

Rotas: `POST /v1/recomendar`, `/v2/recomendar`, `/v3/recomendar`, `GET /`, `/health`, `/model-info`.

### 4.4 Chamar uma versão

```powershell
$body = @{ cliente_id = 5000; top_k = 5 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v3/recomendar" -Method Post -Body $body -ContentType "application/json"
```

> `cliente_id` é `int` (sem aspas). O example do Swagger sugere `"categoria": "string"` — omita ou use uma categoria real.

### 4.5 Comparar as 3 versões (QA)

```powershell
python scripts\comparar_versoes.py --cliente 5000 --top-k 5
```

### 4.6 Drift (PSI)

```powershell
python monitoring\drift.py
```

### 4.7 Dashboard Streamlit

```powershell
streamlit run dashboard\app.py
# → http://localhost:8501
```

### 4.8 APIs individuais (opcional)

```powershell
uvicorn api.v1.main_api:app --port 8001
uvicorn api.v2.main_api:app --port 8002
uvicorn api.v3.main_api:app --port 8003
python scripts\comparar_versoes.py --modo individual --cliente 5000
```

> Correto é `main_api:app` (standalone). `api.vN.main:app` não existe (só tem router).

### 4.9 Docker

Build context = raiz do EAI_10 (para incluir `shared/`):

```powershell
# da raiz do EAI_10
docker build -f Projetos\03_Sistema_Recomendacao_MLOps\docker\Dockerfile -t rec-mlops .

docker run --rm -p 8000:8000 `
  -v "C:\...\03_Sistema_Recomendacao_MLOps\data:/app/data" `
  --env-file "C:\...\EAI_10_MLOps_LLMOps_AgentOps\.env" `
  rec-mlops
```

---

## 5. Resultados validados (dezembro/2026)

**Base**: 18.400 clientes · 212 produtos · 100.000 transações. **Split temporal**: 81.600 treino / 18.400 teste (última compra de cada cliente).

### Métricas

MLflow SQLite (`data/mlflow.db`), experiment `Recomendacao_MLOps`:

| Versão | precision@5 | recall@5 | coverage |
|---|---|---|---|
| v1 (popularidade) | 0,0053 | 0,0265 | 2,4% |
| v2 (ALS) | 0,0046 | 0,0229 | 83,0% |

### Comparativo em runtime

`scripts/comparar_versoes.py --cliente 5000`, 5 itens:

| versão | modelo | itens | c/explic | tempo (ms) |
|---|---|---|---|---|
| v1 | v1 | 5 | 0 | 49,3 |
| v2 | v2 | 5 | 0 | 32,5 |
| v3 | v3 | 5 | 5 | 1466,9 |

### Qualidade das recomendações

Cliente 5000 — histórico: Lavadora 11Kg Inox, Micro-ondas 21L Inox, Smart TV QLED 43''.

- **v1**: 5 Macbooks (top global — ignora o cliente).
- **v2**: Notebook i5, Xbox Series S, iPhone 14, Desktop i3, Macbook Pro (CF puro puxa ticket alto — reflexo do lift ~1,0).
- **v3**: Lavadora Branca, Smart TV OLED 43'', Notebook i5, Smart TV QLED 55'', Fogão 5 Bocas Inox — coerente com o perfil "casa/inox/TV", com 5 explicações contextuais geradas via DeepSeek (`shared/llm_factory`).

### Drift

`monitoring/drift.py`: **PSI = 0,0005** → sem drift relevante (1ª vs 2ª metade do histórico, distribuição de categorias estável).

### Estrutura dos dados

`notebooks/03_teste_estrutura_dados.py`: lift médio ~1,0; 52,6% dos pares em 0,8–1,2; 4,3% > 1,5; máx 2,17 → base sem padrão de co-compra real. O v3 (content) não depende disso.

### Dashboard

Streamlit funcional (histórico + recomendações + explicações + export Excel).

---

## 6. Armadilhas conhecidas

| Armadilha | Sintoma | Fix |
|---|---|---|
| `mlflow ui` sem URI | UI mostra só `Default`; cria `mlflow.db` vazio na raiz | `mlflow ui --backend-store-uri "sqlite:///data/mlflow.db"` |
| `train.py` sem tracking URI | file store `./mlruns` (maintenance mode) ou experiment `Default` | `set_tracking_uri("sqlite:///.../data/mlflow.db")` + `set_experiment("Recomendacao_MLOps")` |
| `DBVendas.db` relativo ao CWD | `unable to open database file` fora da raiz | `DB_PATH` absoluto (`parents[1]/data/DBVendas.db`) |
| `uvicorn api.v1.main:app` | `Attribute "app" not found` | `uvicorn api.app:app` ou `api.vN.main_api:app` |
| `.env` sem `LLM_PROVIDER=deepseek` | Explicações todas do fallback; tenta ollama local | `.env` com `LLM_PROVIDER=deepseek` + `DEEPSEEK_API_KEY` |
| `load_dotenv` sem `override=True` | `AuthenticationError` com chave válida | `override=True` |
| OpenBLAS warning no ALS | Warning de 4 threads | Inofensivo; opcional `$env:OPENBLAS_NUM_THREADS="1"` |
| Startup ~10–15 s | Demora ao subir `api.app` | Normal (3 routers treinam no import) |
| Dashboard não aplica pós-processamento da API v3 | Mostra item já comprado / nome duplicado | Documentado; API v3 está correta (filtro/dedupe/diversificação lá) |
| Cold-start | Cliente fora do treino | v2/v3 retornam `v1-fallback-coldstart` (popularidade, sem explicação) |
| Base sem co-compra real (lift ~1,0) | v2 recomenda por preço; P/R baixos | Narrativa do projeto; v3 (content) não depende disso |
| `MAX_POR_CATEGORIA` definido 2× | Shadowing cosmético (mesmo valor 2) | Não bloqueia |
| `tests/test_v1_popularity.py` vazio | Pytest não roda nada | Pasta `tests/` removida |
| `mlflow.db` MLflow 2.x vs 3.18 | Migração de schema automática | Se der erro, apagar `data/mlflow.db` e retreinar |
| Docker sem `shared/` no context | `ModuleNotFoundError: shared` | Build context = raiz do EAI_10 (copiar `shared/`) |
| Swagger example com `"categoria":"string"` | Lista vazia | Omitir `categoria` ou usar uma real |

Detalhes completos em `AGENT_CONTEXT.md`, seção 6.

---

## 7. Próximos passos

- Buscar/gerar uma base com sinal de co-compra real (lift > 1,5) para reavaliar `peso_cf` e o ALS.
- Replicar o pós-processamento da API v3 no `dashboard/app.py` (filtro/dedupe/diversificação) para o dashboard bater 100% com a API.
- Compartilhar `df`, `cf_model`, `hybrid` entre os routers do `api/app.py` (cache/singleton) para reduzir o startup (~10–15 s) e a memória.
- Agendar o job de drift (`monitoring/drift.py`) sobre recomendações geradas em janelas periódicas.
- Cachear explicações LLM (se o mesmo cliente/produto repetir).
- Explorar explicação alternativa (SHAP / similaridade) em vez de só LLM.
- `model_info.yaml` / `closure.md` por versão (hoje só no `AGENT_CONTEXT`).
- CI/CD e tags Git `v1`, `v2`, `v3`.

---

**Versão**: 2.0 (padrão EAI_10)
**Módulo pai**: `EAI_10_MLOps_LLMOps_AgentOps`
**Submódulo**: `Projetos/03_Sistema_Recomendacao_MLOps`
**Última atualização**: Dezembro 2026

---
