## AGENT_CONTEXT.md — 03_Sistema_Recomendacao_MLOps

> **Propósito:** Contexto técnico completo do Sistema de Recomendação (migrado para o padrão EAI_10).
>
> **Última atualização:** Dezembro 2026  
> **Módulo pai:** EAI_10_MLOps_LLMOps_AgentOps  
> **Submódulo:** Projetos/03_Sistema_Recomendacao_MLOps

---

## 1. Resumo Executivo

**Objetivo:** Sistema de recomendação de produtos sobre o banco relacional `DBVendas.db` (compartilhado com outros projetos; **somente leitura**), com 3 versões (v1 popularidade, v2 ALS, v3 híbrido + LLM), MLflow em SQLite, monitoramento de drift (PSI) e dashboard Streamlit.

**Dataset:** `data/DBVendas.db` (SQLite) — 18.400 clientes, 212 produtos, 100.000 transações. Consulta via `core/data_loader.py` (join `vendas` + `itens_vendas` + `produtos` + `subcategorias` + `categorias`).

### Versões

| Versão | Modelo | Descrição | Uso |
|---|---|---|---|
| **v1** | Popularidade | Top-k por `valor` total vendido (global ou por categoria). Não usa histórico. | Baseline e **fallback de cold-start** |
| **v2** | ALS (`implicit`) | Collaborative Filtering sobre matriz cliente × produto (confiança = `1 + alpha * valor/valor_max`, `alpha=40`). | Referência do sinal comportamental (limitado pela base) |
| **v3** | Híbrido + LLM | `peso_cf * score_CF_norm + (1 - peso_cf) * score_content_norm` (TF-IDF de `produto_nome + categoria`). Pós-processamento (filtro do que já comprou, dedupe por nome, `MAX_POR_CATEGORIA=2`, fallback popularidade) + explicações via LLM. | **Produção** |

### Métricas de avaliação

MLflow SQLite, `data/mlflow.db`, experiment `Recomendacao_MLOps`.

Split temporal: última compra de cada cliente no teste (18.400), resto no treino (81.600).

| Versão | precision@5 | recall@5 | coverage |
|---|---:|---:|---:|
| v1 (popularidade) | 0,0053 | 0,0265 | 2,4% |
| v2 (ALS) | 0,0046 | 0,0229 | 83,0% |

**Leitura:** precision/recall baixos e parecidos entre v1/v2 são esperados — a base sintética **não tem padrão de co-compra real** (lift médio ~1,0; 52,6% dos pares em 0,8–1,2; só 4,3% > 1,5; máx 2,17 — medido em `notebooks/03_teste_estrutura_dados.py`).

O CF tende a agrupar por faixa de preço. A métrica que importa aqui é **coverage**: v2 diversifica (83%) contra 2,4% do v1.

O componente **content-based (v3)** não depende de co-compra e dá recomendações coerentes com o perfil.

Exemplo: cliente 5000 com histórico Inox/TV:

- v1 devolve Macbooks;
- v2 devolve Notebook/Xbox/iPhone;
- v3 devolve Lavadora Branca, Smart TV OLED/QLED, Notebook, Fogão Inox.

**Stack:** FastAPI + Pydantic v2, `implicit` (ALS), scikit-learn (TF-IDF/cosine), MLflow 3.x (**SQLite**), Streamlit + Altair/openpyxl, **`shared/llm_factory`** (DeepSeek, `chat()`), `python-dotenv`.

**Decisão de arquitetura:** projeto **híbrido** — usa `shared/bootstrap.py` + `shared/llm_factory.py` (diferente dos projetos 01 e 02, que são self-contained).

---

## 2. Estrutura de Arquivos

```text
03_Sistema_Recomendacao_MLOps/
├── AGENT_CONTEXT.md
├── README.md
├── requirements.txt
├── .gitignore
├── .env                      # LLM_PROVIDER=deepseek, LLM_MODEL, DEEPSEEK_API_KEY (não versionado)
│
├── api/
│   ├── app.py                # app agregador (monta routers v1/v2/v3)
│   ├── v1/
│   │   ├── main.py           # APIRouter /v1
│   │   └── main_api.py       # FastAPI standalone v1 (porta 8001)
│   ├── v2/
│   │   ├── main.py           # APIRouter /v2
│   │   └── main_api.py       # FastAPI standalone v2 (porta 8002)
│   └── v3/
│       ├── main.py           # APIRouter /v3 (híbrido + pós-processamento + LLM)
│       └── main_api.py       # FastAPI standalone v3 (porta 8003)
│
├── core/
│   ├── data_loader.py        # load_transacoes(), build_matriz_cliente_produto(); DB_PATH absoluto
│   └── schemas.py            # Pydantic v2: RecommendationRequest/Item/Response
│
├── dashboard/
│   └── app.py                # Streamlit (importa módulos direto; não chama APIs via HTTP)
│
├── data/
│   ├── DBVendas.db           # banco compartilhado (read-only; não versionado)
│   ├── mlflow.db             # MLflow SQLite (movido da raiz na migração)
│   └── DBVendas.sql.sqbpro   # arquivo do SQLiteStudio (não usado em runtime)
│
├── docker/
│   └── Dockerfile            # build context = raiz do EAI_10 (inclui shared/)
│
├── llm/
│   ├── deepseek_client.py    # wrapper sobre shared.llm_factory.chat() (mesma interface pública)
│   └── explainer.py          # ThreadPoolExecutor(max_workers=5) + fallback por regra por item
│
├── mlflow_tracking/
│   └── train.py              # split temporal + avaliação v1/v2 + MLflow (SQLite data/mlflow.db)
│
├── models/
│   ├── v1_popularity.py      # top_produtos_globais, top_produtos_por_categoria
│   ├── v2_collaborative.py   # CollaborativeRecommender (ALS)
│   └── v3_hybrid.py          # HybridRecommender (CF + TF-IDF)
│
├── monitoring/
│   └── drift.py              # calcular_psi(), distribuicao_categorias_recomendadas(), classificar_psi()
│
├── notebooks/
│   ├── 01_exploracao_esparsidade.py   # esparsidade da matriz → decisão ALS vs SVD
│   ├── 02_diagnostico_v2.py           # por que o cliente 5000 recebeu Notebook/Xbox/iPhone
│   └── 03_teste_estrutura_dados.py    # lift dos pares → base sem sinal real (narrativa)
│
└── scripts/
    └── comparar_versoes.py   # QA: bate nas 3 versões e imprime tabela comparativa
```

### Mudanças em relação à origem

Origem: `EAI_08_.../03_Sistema_Recomendacao_MLOps/`.

- `mlflow.db` movido para `data/mlflow.db`.
- `core/data_loader.py`: DB_PATH absoluto (`Path(__file__).resolve().parents[1] / "data" / "DBVendas.db"`).
- `mlflow_tracking/train.py`: `set_tracking_uri("sqlite:///.../data/mlflow.db")` + `set_experiment("Recomendacao_MLOps")`.
- `llm/deepseek_client.py`: refatorado para usar `shared.llm_factory.chat()` (bootstrap + .env); interface pública mantida.
- `docker/Dockerfile`: build context = raiz do EAI_10 (copia `shared/`), CMD `uvicorn api.app:app` (corrigido — o antigo apontava para `api.v3.main:app`, que só tem router).
- `requirements.txt`: adicionados `openai`, `python-dotenv`.
- `.gitignore`: adicionados `.env`, `.env.*`, `venv/`.
- `notebooks/01_exploracao_esparsidade.py`: DB_PATH absoluto.
- `tests/`: removido (arquivo vazio; pytest não rodava nada).

---

## 3. Glossário PT/EN

| Termo | Significado |
|---|---|
| `cliente_id` | ID do cliente (inteiro — `{"cliente_id": 5000}` sem aspas) |
| `produto_id` | ID do produto (no banco é inteiro; no schema da API é str) |
| `produto_nome`, `categoria` | Descrição e categoria do produto |
| `valor` | `qtde * valor_unitario` (R$) |
| `data_compra` | `v.data_venda` |
| `top_k` | Quantos itens retornar (default 5) |
| `categoria` | Filtro opcional no request (v1/v2 cold-start e v3 fallback) |
| `peso_cf` | Peso do CF no híbrido v3 (default 0.5; `1 - peso_cf` para content) |
| `score_CF` | Score do ALS (v2) |
| `score_content` | Similaridade de cosseno TF-IDF (`produto_nome + categoria`) |
| `cold-start` | Cliente sem histórico no treino → v1 fallback (`v1-fallback-coldstart`) |
| `MAX_POR_CATEGORIA` | Limite de itens da mesma categoria no resultado da API v3 (2) |
| `lift` | Co-ocorrência observada ÷ esperada por acaso (~1 = ruído) |
| `PSI` | Population Stability Index (drift por categoria) |
| `coverage` | Produtos distintos recomendados ÷ produtos no catálogo |
| `shared/llm_factory` | Factory provider-agnóstica do EAI_10 (`chat()`, `get_provider_info()`) |
| `LLM_PROVIDER` | Variável do `.env` (default no factory: ollama → configurar deepseek) |

---

## 4. Padrões

### 4.1 Bootstrap e shared/ (híbrido — diferente dos projetos 01/02)

O projeto usa `shared/bootstrap.py` e `shared/llm_factory.py` do EAI_10.

Padrão nos scripts que precisam de `shared/` (o `llm/deepseek_client.py`):

```python
_p = Path(__file__).resolve().parent
while _p != _p.parent and not (_p / "shared").is_dir():
    _p = _p.parent
if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from dotenv import load_dotenv
for _env in (Path(__file__).resolve().parents[1] / ".env", _p / ".env"):
    if _env.exists():
        load_dotenv(_env, override=True)
        break

from shared.llm_factory import chat, get_provider_info
```

`load_dotenv(..., override=True)` é obrigatório (variável de ambiente do Windows sobrescreve `.env`).

**Paths do projeto 03 (não usam shared/):**

- `core/data_loader.py`: `PROJECT_ROOT = Path(__file__).resolve().parents[1]`; `DB_PATH = PROJECT_ROOT / "data" / "DBVendas.db"`.
- `mlflow_tracking/train.py`: `PROJECT_ROOT = Path(__file__).resolve().parent.parent`.
- `notebooks/01`: `PROJECT_ROOT = Path(__file__).resolve().parent.parent`.

### 4.2 MLflow — SQLite (não file store!)

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'data' / 'mlflow.db').as_posix()}")
mlflow.set_experiment("Recomendacao_MLOps")
```

- Não usar `MLFLOW_ALLOW_FILE_STORE` (SQLite não tem o bloqueio de maintenance mode).
- Não precisa de `mlruns/`.
- `mlflow ui`: sempre passar o URI — `mlflow ui --backend-store-uri "sqlite:///data/mlflow.db"`. Sem a flag, o UI usa `sqlite:///mlflow.db` (relativo ao CWD) e cria um `mlflow.db` vazio na raiz.
- Experiment: `Recomendacao_MLOps`; runs `v1_popularidade`, `v2_als` (métricas `precision_at_k`, `recall_at_k`, `coverage` + param `versao`).

### 4.3 Pydantic v2

`core/schemas.py` já é compatível (sem `class Config`, sem `.dict()`).

`RecommendationRequest` usa `cliente_id: int` — enviar `{"cliente_id": 5000}` (sem aspas). `explicacao: Optional[str] = None`.

### 4.4 APIs

**Agregador (recomendado):**

```powershell
uvicorn api.app:app --reload
```

Acesso: `http://127.0.0.1:8000/docs`.

Rotas: `/v1/recomendar`, `/v2/recomendar`, `/v3/recomendar`, `/`, `/health`, `/model-info`.

**Individuais:**

```powershell
uvicorn api.v1.main_api:app --port 8001
```

Idem v2/v3 em 8002/8003.

- `main.py` = `APIRouter`; `main_api.py` = FastAPI standalone.
- Os docs antigos diziam `uvicorn api.v1.main:app` — errado (só tem router).
- Startup do agregador leva ~10–15 s (cada router importado faz `load_transacoes()` e treina; v2 e v3 fazem fit do ALS — as duas barras 20/20 no console).
- Cold-start: cliente fora do treino → v2/v3 devolvem `modelo_versao: "v1-fallback-coldstart"` (popularidade, sem explicação).

### 4.5 Pós-processamento da v3 (ordem)

1. Filtro (`produto_id` + `produto_nome` já comprados).
2. Dedupe por nome.
3. Diversificação (`MAX_POR_CATEGORIA=2`).
4. Fallback popularidade (se `< top_k`).
5. LLM.

O híbrido é chamado com `top_k * 5` candidatos.

### 4.6 LLM (shared/llm_factory)

- `llm/deepseek_client.py` = wrapper `DeepSeekClient.explicar_recomendacao(ctx, prod) -> str` que chama `shared.llm_factory.chat(prompt=..., system=..., temperature=0.3, max_tokens=100)`.
- `llm/explainer.py`: `anexar_explicacoes(recs, cliente_contexto, client)` → `ThreadPoolExecutor(max_workers=5)`; falha de um item cai em `_fallback_explicacao()` (frase por regra) e não derruba o request.
- Chamada síncrona dentro do endpoint (diferente do projeto 02, que usa fila + worker). Volume esperado é baixo.
- `.env` (raiz do EAI_10 ou do 03):

```env
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
```

**Atenção:** o default do `shared/llm_factory` é `LLM_PROVIDER=ollama` — sem o `.env` ele tenta localhost:11434 e falha (cai no fallback por regra).

### 4.7 Monitoramento (monitoring/drift.py)

Funções puras: `calcular_psi()`, `classificar_psi()`, `distribuicao_categorias_recomendadas()`.

Limites:

| PSI | Classificação |
|---|---|
| < 0,1 | Sem drift |
| 0,1–0,25 | Moderado |
| > 0,25 | Significativo |

`__main__`: compara 1ª vs 2ª metade do histórico (categorias vendidas) → PSI = 0,0005 (sem drift).

### 4.8 Dashboard (dashboard/app.py)

Streamlit; importa os módulos direto (não chama as APIs via HTTP); `@st.cache_resource` para carregar `df`, `cf_model`, `hybrid` uma vez.

**Sidebar:**

- `cliente_id`;
- `top_k`;
- `peso_cf` (slider);
- versão;
- checkbox "Gerar explicação via LLM (v3)".

Mostra histórico do cliente, recomendações, export Excel (`openpyxl`).

<text color="warning" weight="semibold">Observação:</text> o dashboard chama `hybrid.recomendar()` cru — não aplica o pós-processamento da API v3 (filtro/dedupe/diversificação). Por isso pode exibir item já comprado ou nome duplicado (ex.: duas Lavadoras 11Kg, Micro-ondas Inox 2×). Ver seção 6.

### 4.9 Docs

`AGENT_CONTEXT.md` (10 seções) + `README.md` (7 seções); rodapé com Versão / Módulo pai / Submódulo / Última atualização.

---

## 5. Notebooks

| Arquivo | Status | Conteúdo |
|---|---|---|
| `notebooks/01_exploracao_esparsidade.py` | <badge color="success">Validado</badge> | Esparsidade da matriz cliente × produto; decide ALS (dados implícitos) vs SVD |
| `notebooks/02_diagnostico_v2.py` | <badge color="success">Validado</badge> | Por que o cliente 5000 recebeu Notebook/Xbox/iPhone (similaridade ALS, co-compra) |
| `notebooks/03_teste_estrutura_dados.py` | <badge color="success">Validado</badge> | Lift dos pares de produtos: médio ~1,0; 52,6% em 0,8–1,2; 4,3% > 1,5; máx 2,17 → base sem sinal real |

Os três já estão como `.py` (não `.ipynb`) e usam `core.data_loader`.

### Números de treino/avaliação (retreino dez/2026)

- Split: 81.600 treino / 18.400 teste (última compra de cada cliente).
- v1: P@5 0,005293 · R@5 0,026467 · coverage 0,023585.
- v2: P@5 0,004587 · R@5 0,022935 · coverage 0,830189.

### Comparativo em runtime

Execução: `scripts/comparar_versoes.py --cliente 5000`, 5 itens.

| Versão | Modelo | Itens | c/explic. | Tempo (ms) |
|---|---|---:|---:|---:|
| v1 | v1 | 5 | 0 | 49,3 |
| v2 | v2 | 5 | 0 | 32,5 |
| v3 | v3 | 5 | 5 | 1466,9 |

---

## 6. Erros Comuns / Armadilhas

### 6.1 `mlflow ui` cria `mlflow.db` vazio na raiz

**Sintoma:** UI mostra só Default, e aparece um `mlflow.db` na pasta atual.

**Causa:** sem `--backend-store-uri`, o MLflow 3 usa `sqlite:///mlflow.db` relativo ao CWD.

**Fix:**

```powershell
mlflow ui --backend-store-uri "sqlite:///data/mlflow.db"
```

Ou `$env:MLFLOW_TRACKING_URI` na sessão. Apagar o `mlflow.db` vazio da raiz.

### 6.2 `mlflow_tracking/train.py` sem tracking URI

**Sintoma:** `MlflowException: maintenance mode` (se cair no file store `./mlruns`) ou runs no experiment Default.

**Fix:** `set_tracking_uri("sqlite:///.../data/mlflow.db")` + `set_experiment("Recomendacao_MLOps")`.

### 6.3 `DBVendas.db` relativo ao CWD

**Sintoma:** `OperationalError: unable to open database file` quando roda de fora da raiz.

**Fix:**

```python
DB_PATH = Path(__file__).resolve().parents[1] / "data" / "DBVendas.db"
```

### 6.4 `uvicorn api.v1.main:app` não existe

**Sintoma:** `Error loading ASGI app. Attribute "app" not found in module "api.v1.main"`.

**Causa:** `main.py` só tem router (`APIRouter`).

**Fix:** `uvicorn api.app:app` (agregador) ou `uvicorn api.v1.main_api:app` (standalone).

### 6.5 `shared/llm_factory` default = ollama

**Sintoma:** explicações todas do fallback por regra; log/erro do localhost:11434 recusado.

**Causa:** `.env` sem `LLM_PROVIDER=deepseek`.

**Fix:** `.env` na raiz do EAI_10 (ou do 03) com:

```env
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
```

### 6.6 `load_dotenv` sem `override=True`

**Sintoma:** `AuthenticationError` com chave válida no `.env`.

**Causa:** variável de ambiente do Windows sobrescreve o `.env`.

**Fix:** `load_dotenv(..., override=True)` (já aplicado no `deepseek_client.py`).

### 6.7 OpenBLAS warning no ALS

**Sintoma:** `RuntimeWarning: OpenBLAS is configured to use 4 threads...` no `train.py` / startup da API.

**Impacto:** nenhum (só aviso de performance).

**Fix opcional:**

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
```

Antes de rodar.

### 6.8 Startup do agregador ~10–15 s

**Causa:** `api/app.py` importa os 3 routers; cada um faz `load_transacoes()` e treina (v2 e v3 fazem fit do ALS; v3 faz TF-IDF).

Não é bug.

**Oportunidade futura:** `lru_cache`/singleton compartilhado para `df`, `cf_model`, `hybrid`.

### 6.9 Dashboard não aplica pós-processamento da API v3

**Sintoma:** o Streamlit (versão v3) mostra item já comprado ou nome duplicado (ex.: Lavadora 11Kg Inox comprada aparece; Micro-ondas 21L Inox 2×).

**Causa:** `dashboard/app.py` chama `hybrid.recomendar()` cru; o filtro/dedupe/diversificação vive no `api/v3/main.py`.

**Status:** documentado; a API v3 está correta (o `comparar_versoes.py` mostra o resultado filtrado).

**Fix opcional:** replicar o bloco de pós-processamento no dashboard.

### 6.10 Cold-start

Cliente sem histórico → v2/v3 retornam popularidade (`modelo_versao: "v1-fallback-coldstart"`), sem explicação.

Comportamento esperado.

### 6.11 Base sintética sem co-compra real (lift ~1,0)

**Sintoma:** CF (v2) recomenda por faixa de preço; precision/recall baixos e parecidos com v1.

**Causa:** `data/DBVendas.db` é sintético, sem afinidade cliente-produto intencional (medido em `notebooks/03`).

**Decisão:** manter a base (compartilhada com outros projetos) e tratar como narrativa do projeto. O v3 (content-based) não sofre com isso.

### 6.12 `MAX_POR_CATEGORIA` definido 2× (v3)

Em `api/v3/main.py` e `api/v3/main_api.py` aparece no módulo e dentro da função (mesmo valor 2) — shadowing cosmético, funciona.

### 6.13 `tests/test_v1_popularity.py` estava vazio

Pytest não rodava nada. Decisão: pasta `tests/` removida na migração.

### 6.14 `mlflow.db` antigo (MLflow 2.x) vs 3.18

Na primeira execução com 3.18, o MLflow atualiza o schema automaticamente (`Creating initial MLflow database tables...` / `Updating database tables`).

Se houver incompatibilidade, apagar `data/mlflow.db` e rodar `train.py` de novo (recria do zero).

### 6.15 Docker precisa de `shared/` no build context

Build context = raiz do EAI_10 (não a pasta do 03):

```powershell
docker build -f Projetos/03_.../docker/Dockerfile -t rec-mlops .
```

O Dockerfile copia `shared/` + `Projetos/03_.../`.

`DBVendas.db` e `.env` via volume/`--env-file` no `docker run`.

### 6.16 `modelo_versao` do v1 no Swagger

O example do Swagger sugere `"categoria": "string"` — filtrar por categoria inexistente devolve lista vazia.

Usar `cliente_id` real e omitir `categoria`.

---

## 7. O que não está aqui

- `data/DBVendas.db` (banco compartilhado, read-only) — não versionado; não reproduzido neste doc.
- `data/mlflow.db` — binário SQLite; recriado pelo `train.py` se apagado.
- `DBVendas.sql.sqbpro` — arquivo do SQLiteStudio (não usado em runtime).
- `.env` — segredos; só as chaves documentadas.
- Histórico antigo do MLflow (anterior ao retreino): o `mlflow.db` original ficou na raiz e foi substituído; o `data/mlflow.db` foi criado no retreino.
- `_legacy/` — este projeto não tem código v1 legado a isolar: v1 é fallback ativo (usado por cold-start) e continua em `models/` e `api/v1/`.
- Notebooks em `.ipynb` — os três diagnósticos são `.py`.
- Testes — removidos (arquivo vazio).

---

## 8. Conexões com outros módulos

| Módulo / Componente | Conexão |
|---|---|
| `shared/llm_factory.py` | Usado (provider-agnóstico, `chat()`); configuração via `.env` (`LLM_PROVIDER=deepseek`) |
| `shared/bootstrap.py` | Padrão de descoberta da pasta `shared/` (usado no `deepseek_client.py`) |
| `EAI_10_MLOps_LLMOps_AgentOps/01_Fundamentos_MLOps` | Conceitos de pipeline, MLflow, avaliação |
| `EAI_10_MLOps_LLMOps_AgentOps/03_Monitoramento_ML` | PSI (categorias recomendadas vs baseline) — aplicação prática |
| `EAI_10_MLOps_LLMOps_AgentOps/04_LLMOps` | `shared/llm_factory` + explicações (síncronas, ThreadPoolExecutor) |
| `EAI_10_MLOps_LLMOps_AgentOps/07_FinOps_e_Custos` | Custo por explicação (DeepSeek max_tokens=100) |
| `Projetos/01_Diabetes_MLOps` | Mesmo padrão Pydantic v2 / FastAPI; MLflow file store (lá) vs SQLite (aqui) |
| `Projetos/02_Deteccao_Fraudes_MLOps` | Vizinhança MLOps (drift PSI, versionamento v1/v2/v3); lá self-contained, aqui usa shared/ |
| `Projetos/04_Assistente_Tecnico_IA` | Próximo projeto da migração |
| `data/DBVendas.db` | Compartilhado com o projeto do agente de vendas (read-only) |

---

## 9. FAQ (10+)

### 1. Por que v3 e não v2 em produção?

A base não tem sinal comportamental forte (lift ~1,0). O ALS (v2) agrupa por faixa de preço. O v3 combina conteúdo (TF-IDF), que é coerente com o perfil, e o CF (peso 0,5), além de filtrar/diversificar e explicar via LLM.

Ex.: cliente 5000 (Inox/TV) → v2 dá Notebook/Xbox/iPhone; v3 dá Lavadora Branca, TVs OLED/QLED, Notebook, Fogão Inox.

### 2. Por que o precision@5 é tão baixo (0,005)?

É a limitação da base sintética: o cliente comprou ~1 item na última compra e a chance de acertar exatamente aquele item entre 212 produtos é baixa.

O que importa aqui é a coverage (v2 83% vs v1 2,4%) — o sistema não devolve sempre os mesmos best-sellers.

### 3. O que é peso_cf e qual o valor ideal?

Dial entre CF e content no híbrido (default 0,5).

Nessa base, o content é mais confiável (testado: 0,9 replica o ruído do v2; 0,1 fica só no perfil Inox). Reavaliar se a base mudar.

### 4. Por que `mlflow.db` está em `data/`?

Decisão de migração (consistente com o 01/02, que isolam dados em `data/`).

O `train.py` usa URI absoluto (`sqlite:///.../data/mlflow.db`). O `mlflow ui` precisa de `--backend-store-uri "sqlite:///data/mlflow.db"` (senão cria um banco vazio na raiz).

### 5. Por que SQLite e não file store (`mlruns/`)?

O MLflow 3.13+ bloqueia file store (maintenance mode); SQLite é o backend recomendado e não tem esse problema — sem `MLFLOW_ALLOW_FILE_STORE`, sem `mlruns/`.

### 6. O LLM está usando `shared/llm_factory`?

Sim. `llm/deepseek_client.py` é wrapper sobre `chat()`; provider/modelo vêm do `.env` (`LLM_PROVIDER=deepseek`, `LLM_MODEL=deepseek-chat`).

Se o `.env` faltar, o factory default é ollama → falha → fallback por regra (API não quebra).

### 7. A API quebra se o LLM falhar?

Não. `explainer.py` usa `ThreadPoolExecutor(max_workers=5)` e `_fallback_explicacao()` por item. O request retorna 200 com explicação por regra.

### 8. Qual o comando certo para subir a API?

```powershell
uvicorn api.app:app
```

Agregador, porta 8000.

Ou:

```powershell
uvicorn api.vN.main_api:app --port 800X
```

Standalone.

Não usar `api.vN.main:app` (só tem router).

### 9. Por que o startup leva ~10–15 s?

O `api/app.py` importa os 3 routers; cada um carrega `DBVendas.db` e treina (v2 e v3 fazem fit do ALS; v3 faz TF-IDF).

As duas barras 20/20 são o ALS.

### 10. O dashboard e a API v3 dão o mesmo resultado?

Não exatamente: o dashboard chama `hybrid.recomendar()` cru (sem filtro/dedupe/diversificação) e por isso pode mostrar item já comprado ou nome duplicado.

A API v3 aplica o pós-processamento. Ver armadilha 6.9.

### 11. Onde está a v1 no código?

Não foi isolada em `_legacy/`: a v1 é fallback ativo de cold-start (v2/v3 caem nela) e baseline comparativo no MLflow.

Continua em `models/v1_popularity.py`, `api/v1/`, `dashboard/app.py`.

### 12. Como testar o cold-start?

POST `/v2/recomendar` ou `/v3/recomendar` com um `cliente_id` inexistente (ex.: `9999999`): resposta vem com `modelo_versao: "v1-fallback-coldstart"` e itens de popularidade (sem explicação).

### 13. Como rodar o drift?

```powershell
python monitoring\drift.py
```

PSI 0,0005 (sem drift) comparando 1ª vs 2ª metade do histórico. As funções (`calcular_psi`, `classificar_psi`) são puras, prontas para um job periódico sobre recomendações geradas.

### 14. O `DBVendas.db` pode ser movido/copiad​o?

Não. É compartilhado com outros projetos (agente de vendas) e é read-only. O `data_loader.py` aponta para `data/DBVendas.db` via path absoluto.

### 15. Como rodar via Docker?

Build context = raiz do EAI_10 (para incluir `shared/`):

```powershell
docker build -f Projetos/03_.../docker/Dockerfile -t rec-mlops .
```

Run com `-v .../03_.../data:/app/data` e `--env-file .../EAI_10_.../.env`.

---

## 10. Tags de Busca

`#mlops` `#recommendation-system` `#collaborative-filtering` `#als` `#implicit` `#content-based` `#tf-idf` `#hybrid-recommender` `#cold-start` `#fastapi` `#pydantic-v2` `#mlflow-sqlite` `#drift-detection` `#psi` `#lift-analysis` `#llm` `#deepseek` `#shared-llm-factory` `#streamlit` `#scikit-learn` `#api-versioning` `#v1` `#v2` `#v3` `#migracao-eai10` `#dbvendas-readonly` `#dashboard-postprocessing-gap`

---

**Versão:** 2.0 (padrão EAI_10)  
**Módulo pai:** EAI_10_MLOps_LLMOps_AgentOps  
**Submódulo:** Projetos/03_Sistema_Recomendacao_MLOps  
**Última atualização:** Dezembro 2026

---
