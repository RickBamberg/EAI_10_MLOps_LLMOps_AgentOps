# AGENT_CONTEXT.md — 04_Assistente_Tecnico_IA

> **Propósito:** Contexto técnico completo do Assistente Técnico IA (migrado para o padrão EAI_10).
>
> **Última atualização:** Dezembro 2026  
> **Módulo pai:** EAI_10_MLOps_LLMOps_AgentOps  
> **Submódulo:** Projetos/04_Assistente_Tecnico_IA

---

## 1. Resumo Executivo

**Objetivo:** Aplicação de chat que responde perguntas técnicas sobre os módulos do curso (EAI_00 a EAI_10) usando **RAG semântico** sobre os `AGENT_CONTEXT.md`, com dois servidores (Flask + FastAPI) e três versões de backend RAG.

**Corpus:** `AGENT_CONTEXT.md` dos módulos do curso (EAI_00..EAI_10) — após reindexação (dez/2026): **2.502 chunks**. Original: 1.553 (v1/FAISS) e 1.763 (v2/v3/ChromaDB).

### Versões de backend RAG

| Versão | Backend | Banco | Chunks | Query Expansion |
|---|---|---|---:|---|
| **v1** | FAISS + pkl | `Especialista_em_AI_New/data/cache/indice_rag.pkl` | 2.502 | Não |
| **v2** | ChromaDB puro | `Especialista_em_AI_New/data/chroma_db/` | 2.502 | Sim (via LLM) |
| **v3** | LangChain 1.x / LCEL | mesmo ChromaDB da v2 | 2.502 | Sim (LCEL) |

### Servidores

| Arquivo | Framework | Porta | Interface |
|---|---|---:|---|
| `app.py` | Flask | 5000 | Chat HTML (`templates/index.html`) |
| `api.py` | FastAPI | 8000 | REST JSON + Swagger (`/docs`) |

Ambos importam `v3.assistente` (por linha ativa; troca por comentário). Rotas: `POST /chat`, `POST /limpar`, `GET /status`.

**Stack:** Flask 3.x, FastAPI, Pydantic v2, `openai` (v1/v2), `langchain` 1.x + `langchain-openai`/`langchain-chroma`/`langchain-huggingface` (v3), `sentence-transformers`, `faiss-cpu` (v1), `chromadb` (v2/v3), `python-dotenv`.

**Decisão de arquitetura:** projeto **híbrido** — usa `shared/bootstrap.py` para descoberta da raiz e `shared/tool_runner.py` (importado para compatibilidade; o fluxo atual é RAG direto, sem function calling). O LLM é chamado direto (OpenAI SDK em v1/v2; `ChatOpenAI` em v3), lendo `DEEPSEEK_API_KEY`/`LLM_MODEL` do `.env`.

**Suporte Docker:** `Dockerfile` + `docker-compose.yml` com profiles `flask`/`fastapi`; build context = raiz do EAI_10 (para incluir `shared/`).

---

## 2. Estrutura de Arquivos

```text
04_Assistente_Tecnico_IA/
├── AGENT_CONTEXT.md
├── README.md
├── requirements.txt
├── .dockerignore
├── .env                       # DEEPSEEK_API_KEY, LLM_MODEL (não versionado)
│
├── app.py                     # Flask — porta 5000 (HTML chat)
├── api.py                     # FastAPI — porta 8000 (REST + Swagger)
│
├── Dockerfile                 # build context = raiz do EAI_10
├── docker-compose.yml         # profiles: flask (5000) | fastapi (8000)
├── bild_docker.txt            # comandos Docker (referência)
│
├── docs/
│   ├── arquitetura.md
│   ├── evolucao.md
│   └── mlops.md
│
├── templates/
│   └── index.html             # interface de chat (dark mode)
├── static/                    # (vazio)
│
├── v1/assistente.py           # FAISS + pkl
├── v2/assistente.py           # ChromaDB puro + query expansion
├── v3/assistente.py           # LangChain 1.x / LCEL
│
└── test/
    ├── teste_dsml.py
    ├── teste_manual.py
    └── teste_rapido.py
```

### Dados (fora do projeto, compartilhados)

Localizados no nível `Especialista_em_AI_New`, a raiz que contém `shared/`:

```text
Especialista_em_AI_New/
├── shared/
│   ├── bootstrap.py
│   ├── llm_factory.py
│   ├── tool_runner.py
│   └── tool_runner_ext.py
│
└── data/
    ├── cache/indice_rag.pkl          # v1 (FAISS)
    ├── chroma_db/                    # v2/v3 (ChromaDB)
    └── historico/
        ├── v1_historico_global.json
        ├── v2_historico_global.json
        └── v3_historico_global.json
```

### Mudanças em relação à origem

Origem: `EAI_07_AI_Generative/06_Projetos_Reais/Assistente_Tecnico_IA/`.

- Renumerado/promovido → `EAI_10_MLOps_LLMOps_AgentOps/Projetos/04_Assistente_Tecnico_IA`.
- v1/v2/v3: `device="cpu"` no SentenceTransformer (evita GPU 930M sm_50); `load_dotenv(..., override=True)` com fallback para `.env` do EAI_10; paths de dados via `bs.get_*` (resolvem para `Especialista_em_AI_New/data/...`).
- v3: `_MEMORIA_PATH` corrigido para `v3_historico_global.json` (era `v2_...` por copy-paste).
- v1: `'arquivo': ''` nas fontes (compatibilidade com FonteSchema do FastAPI); bloco duplicado de `esta_pronto/info_indice` removido.
- `api.py`: removido `from flask import jsonify`; `/status` retorna `info_indice()` direto.
- `Dockerfile` / `docker-compose.yml`: build context = raiz do EAI_10 (copia `shared/`); volumes apontando para `Especialista_em_AI_New/data` e `.env`.
- `requirements.txt`: `faiss-cpu>=1.9.0` (NumPy 2.x), LangChain 1.x (remove `pydantic_v1`), `opentelemetry-*==1.44.0` se necessário.
- `test/teste_manual.py`: path relativo ao projeto.
- `mlflow_tracking`, etc.: não se aplica (projeto não tem MLflow).

---

## 3. Glossário PT/EN

| Termo | Significado |
|---|---|
| `chunk_busca` | Texto indexado (vetorizado para busca) |
| `chunk_contexto` | Trecho maior devolvido como contexto ao LLM |
| `modulo` | Módulo do curso (ex.: EAI_07_GenAI_e_LLM) |
| `titulo` | Título da seção do AGENT_CONTEXT.md |
| `score` | Similaridade (cosseno/produto interno) — v2/v3 convertem `1 - dist/2` para [0,1] |
| `score_min` | Score mínimo para aceitar um chunk (0.45) |
| Query expansion | Reformular a pergunta com histórico/termos técnicos antes da busca |
| `_precisa_rag` | Decide se a pergunta usa RAG (perguntas gerais → system prompt direto) |
| `_get_indice()` | v1: dict FAISS; v2: chromadb.Collection; v3: Chroma (LangChain) |
| `_pronto` | Flag do pré-carregamento em thread background |
| estado (DFA) | Não se aplica |
| `historico_global` | Memória conversacional persistida por versão em JSON |
| LCEL | LangChain Expression Language (prompt \| llm \| parser) |
| DSML | Formato de tool call do DeepSeek (tratado pelo shared/tool_runner.py) |
| cold start | Não se aplica (RAG é stateless; cliente novo usa o mesmo índice) |
| `shared/bootstrap` | Descoberta da raiz do "projetão" (`shared/`) e paths centrais |

---

## 4. Padrões

### 4.1 Bootstrap e path resolution (v1, v2, v3)

```python
_HERE = Path(__file__).resolve().parent
_root = _HERE

while _root != _root.parent and not (_root / "shared" / "llm_factory.py").exists():
    _root = _root.parent

if not (_root / "shared" / "llm_factory.py").exists():
    raise RuntimeError(...)

sys.path.insert(0, str(_root))

import shared.bootstrap as bs
bs.setup()

for _env in (PROJECT_ROOT / ".env", _root / ".env"):
    if _env.exists():
        load_dotenv(_env, override=True)
        break
```

**Paths de dados:** usar sempre `bs.get_cache_path()`, `bs.get_chroma_path()`, `bs.get_historico_path()` — resolvem para `Especialista_em_AI_New/data/...` (o nível que contém `shared/`).

Não usar `Path(__file__).parents[N] / "data"` (o `04/data/` não existe; os dados são compartilhados).

### 4.2 LLM (v1/v2 vs v3)

**v1 e v2:**

```python
openai.OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

_LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
```

**v3:** `ChatOpenAI(model=..., api_key=..., base_url=..., temperature=0.2, max_tokens=3000)` + LCEL:

- `PromptTemplate | ChatOpenAI | StrOutputParser` para expansion.
- `ChatPromptTemplate | ChatOpenAI | StrOutputParser` para RAG, com `MessagesPlaceholder("historico")`.

`shared/llm_factory.py` existe no EAI_07/EAI_10, mas este projeto chama o provider direto (didático — LCEL em v3).

`.env` com `DEEPSEEK_API_KEY` e `LLM_MODEL` (opcional `LLM_PROVIDER=deepseek`).

### 4.3 Embeddings (CPU)

**v1/v2:**

```python
SentenceTransformer(
    'all-MiniLM-L6-v2',
    device='cpu'
)
```

Obrigatório (GeForce 930M sm_50 incompatível com PyTorch CUDA atual).

**v3:**

```python
HuggingFaceEmbeddings(
    model_name='all-MiniLM-L6-v2',
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
```

Alternativa global:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
```

### 4.4 Interface pública comum (para trocar de versão por 1 import)

```python
responder(pergunta: str) -> dict
limpar_historico() -> dict
esta_pronto() -> bool
info_indice() -> dict      # {status, pronto, rag, chunks}
```

Em `app.py` e `api.py`, trocar a linha ativa:

```python
# from v1.assistente import responder, limpar_historico, esta_pronto, info_indice
# from v2.assistente import responder, limpar_historico, esta_pronto, info_indice
from v3.assistente import responder, limpar_historico, esta_pronto, info_indice
```

### 4.5 Query expansion (v2/v3)

`_expandir_query(pergunta, historico_recente)` — se há histórico, o LLM decide se é:

- **CONTINUAÇÃO:** resolve pronomes/referências via histórico.
- **INDEPENDENTE:** menciona novo módulo/tema → ignora histórico.

Implementação:

- v2: `_llm.chat.completions.create(...)`.
- v3: `expansion_chain.invoke(...)`.

**Fallback:** se a expansão falhar/vier vazia → usa a pergunta original.

`_precisa_rag(pergunta)`: palavras-chave gerais (módulos, lista, estrutura, visão geral, ...) → sem RAG (system prompt responde direto); exceção: se contém como, código, função, algoritmo → usa RAG mesmo assim.

### 4.6 Memória (histórico global)

- Arquivo por versão: `data/historico/v{1,2,3}_historico_global.json`.
- Formato: `[{role, content, timestamp}]`.
- `_MAX_HISTORICO = 20` (v1/v2) e 20 (v3, alinhado); janela de 20 mensagens no contexto.
- Sem distinção de usuário (memória global do assistente).
- `limpar_historico()` apaga o arquivo da versão.

### 4.7 APIs

**Flask (`app.py`):**

- `/` (HTML).
- `POST /chat`.
- `POST /limpar`.
- `GET /status`.

**FastAPI (`api.py`):**

- `/` → redirect `/docs`.
- `POST /chat` (`PerguntaRequest`).
- `POST /limpar` (`LimparResponse`).
- `GET /status` (`StatusResponse`).
- `/docs`, `/redoc`.

`PerguntaRequest.pergunta: str = Field(..., min_length=1)`.

`FonteSchema`: `modulo`, `titulo`, `score`, `arquivo`, `trecho` — v1 deve retornar `arquivo: "";` v2/v3 preenchem.

O endpoint `chat` no FastAPI é `async def`, mas chama `responder()` síncrono (bloqueia o event loop — aceitável para volume baixo; opcional `run_in_threadpool`).

`api.py` não importa mais `flask.jsonify`.

### 4.8 Pré-carregamento em background

Cada `assistente.py` dispara `threading.Thread(target=_precarregar, daemon=True)` no import e marca `_pronto = True` ao final.

`_get_indice()` / `_get_vectorstore()` esperam até ~30s.

`/status` reporta `pronto` + `chunks`.

### 4.9 Docker

- `Dockerfile` na raiz do 04; build context = raiz do EAI_10 (copia `shared/` + `Projetos/04_.../`).
- `docker-compose.yml` com `build.context: ../..` e `dockerfile: Projetos/04_Assistente_Tecnico_IA/Dockerfile`.
- Profiles: `flask` (5000) e `fastapi` (8000).
- Volumes: `Especialista_em_AI_New/data:/app/data` (índices + histórico) e `.env:/app/.env`.
- Container: `WORKDIR /app`; `bs.get_project_root()` → `/app`; `bs.get_chroma_path()` → `/app/data/chroma_db`.

### 4.10 Docs

`AGENT_CONTEXT.md` (10 seções) + `README.md` (7 seções); rodapé com Versão / Módulo pai / Submódulo / Última atualização.

---

## 5. Notebooks

Projeto não tem notebooks `.ipynb`. Os scripts de diagnóstico estão em `.py`:

| Arquivo | Status | Conteúdo |
|---|---|---|
| `test/teste_dsml.py` | QA | Compara busca com pergunta original vs expandida para “formato DSML do DeepSeek” |
| `test/teste_manual.py` | QA | Testa fluxo manual (query expansion + busca) apontando para v2/v3 |
| `test/teste_rapido.py` | QA | (não recebido; existe na árvore) |

### Números reais (validação dez/2026)

**Corpus reindexado:** 2.502 chunks (EAI_00..EAI_10). Original: 1.553 (FAISS v1) / 1.763 (ChromaDB v2/v3).

### `/chat` — “O que é RAG?”

| Versão | Fontes | Score | Arquivo |
|---|---:|---|---|
| v1 | 5 | ~0,47–0,56 | `""` |
| v2 | 5 | ~0,84–0,85 | Preenchido (ex.: EAI_08_AI_Engineering/AGENT_CONTEXT.md) |
| v3 | 5 | ~0,84–0,85 | Preenchido; resposta via LCEL |

**GET `/status`:** `pronto: true`, `rag: "carregado"`, `chunks` = total do índice ativo.

**Teste de troca de versão (Flask e FastAPI):** v1/v2/v3 respondem 200; v1 só funciona no FastAPI após adicionar `'arquivo': ''` nas fontes.

---

## 6. Erros Comuns / Armadilhas

### 6.1 CUDA sm_50 (GeForce 930M) — AcceleratorError: no kernel image

**Sintoma:** `CUDA error: no kernel image is available for execution on the device` ao instanciar SentenceTransformer.

**Fix:** `SentenceTransformer(..., device='cpu')` ou:

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
```

v3 já usa `model_kwargs={'device':'cpu'}`. Vale para a reindexação e para v1/v2.

### 6.2 faiss-cpu 1.8.0 × NumPy 2.x — ValueError: input not a numpy array

**Sintoma:** `idx.add(np.zeros((2,4), dtype=np.float32))` falha no `swig_ptr`, com mensagem enganosa.

**Causa:** `faiss-cpu 1.8.0` compilado contra API C do NumPy 1.x; o `esp_ai` está com NumPy 2.x.

**Fix:**

```powershell
pip install -U "faiss-cpu>=1.9.0"
```

Aqui ficou 1.16.1.

Não baixar NumPy para 1.26 (pode quebrar sklearn/scipy/mlflow do `esp_ai`).

Alternativa defensiva no código:

```python
embs = np.ascontiguousarray(
    embs,
    dtype=np.float32
)
```

Após `encode(..., convert_to_numpy=True)`.

### 6.3 langchain_core.pydantic_v1 ausente (ModuleNotFoundError)

**Sintoma:**

```python
from langchain_core.pydantic_v1 import BaseModel, root_validator
```

Em `langchain_huggingface`.

**Causa:** `langchain-core 1.x` + `langchain-huggingface 0.x` (shim removido na 1.x).

**Fix:** atualizar todos para a série 1.x:

- `langchain`
- `langchain-core`
- `langchain-community`
- `langchain-chroma`
- `langchain-openai`
- `langchain-huggingface`

### 6.4 FastAPI — ResponseValidationError: fontes[N].arquivo Field required

**Sintoma:** 500 no `POST /chat` do FastAPI, 5 validation errors em `('response','fontes',N,'arquivo')`.

**Causa:** `FonteSchema` exige `arquivo`, mas o `v1/assistente.py` não o retorna (FAISS não guarda nome de arquivo).

**Fix:** no v1, adicionar `'arquivo': r.get('arquivo', '')` nas fontes.

Flask não valida (passaria sem o campo).

### 6.5 Paths: 04/data/... não existe

**Sintoma:**

- Cache RAG não encontrado: `...\04_...\data\cache\indice_rag.pkl`.
- `No such file or directory: ...\04\data\historico\v1_historico_global.json`.

**Causa:** código apontando para `04/data/` (local); os dados estão em `Especialista_em_AI_New/data/` (compartilhado, nível que contém `shared/`).

**Fix:** usar:

- `bs.get_cache_path()`.
- `bs.get_chroma_path()`.
- `bs.get_historico_path()`.

### 6.6 api.py importava jsonify do Flask

**Sintoma:** `/status` no FastAPI chamava `jsonify(...)` (objeto Flask) → falha de serialização.

**Fix:** remover o import; `/status` retorna `info_indice()` (dict) direto.

### 6.7 v3 gravava histórico no arquivo da v2

**Sintoma:** `_MEMORIA_PATH` do v3 era `v2_historico_global.json` (copy-paste).

**Fix:** `v3_historico_global.json`.

### 6.8 load_dotenv sem override=True

**Sintoma:** `AuthenticationError` com chave válida no `.env` (variável do Windows sobrescreve).

**Fix:** `load_dotenv(..., override=True)`; procurar `.env` do projeto e depois o do EAI_10/raiz.

### 6.9 _pronto = True mesmo sem índice

**Sintoma:** `/status` diz `pronto: true`, `chunks: 0` quando o arquivo não existe.

**Impacto:** não quebra (busca retorna `[]`; cai no LLM sem contexto).

**Fix opcional:** marcar `_pronto` só se `_carregar_indice()` não for `None`.

### 6.10 Docker — build context e volumes

Build context precisa ser a raiz do EAI_10 (para copiar `shared/`):

```powershell
docker build -f Projetos/04_.../Dockerfile -t assistente-ia .
```

Executar a partir da raiz do EAI_10.

**Volumes:** montar `Especialista_em_AI_New/data` em `/app/data` e `.env` em `/app/.env`; dentro do container `bs.get_*` resolve para `/app/data/...`.

### 6.11 Histórico global e troca de versão

- Cada versão tem seu próprio `vX_historico_global.json`.
- `limpar_historico()` apaga só o da versão ativa.
- O `/chat` devolve `historico[-10:]` (últimas 5 trocas).

### 6.12 Reindexação (2026-12-26)

**Escopo:** `Especialista_em_AI_New` (EAI_00..EAI_10) → 2.502 chunks.

- FAISS e ChromaDB precisam do mesmo escopo; senão v1 e v2/v3 divergem.
- Reindexar só um dos bancos deixa as versões inconsistentes.

### 6.13 shared/tool_runner importado mas não usado no fluxo

O import é inofensivo (dispara o `load_dotenv` interno do `tool_runner`).

O assistente faz RAG direto, sem function calling. Documentado para não confundir quem lê.

### 6.14 max_tokens alto na v3 (ChatOpenAI(max_tokens=3000))

**Impacto:** custo/limite; por isso a expansão usa `max_tokens=120` e a RAG usa 3000. Ajustável conforme provider.

### 6.15 temperature na v3 (0.2 na RAG, 0.0 na expansão)

v1/v2 usam default do provider (sem temperature). Documentado.

### 6.16 fonte.arquivo vazio na v1

Esperado: o `indice_rag.pkl` da v1 não guarda o nome do arquivo.

Se quiser preencher, seria preciso enriquecer os metadados na indexação da v1 (fora do escopo da migração).

---

## 7. O que não está aqui

- Índices binários: `Especialista_em_AI_New/data/cache/indice_rag.pkl` e `data/chroma_db/` — gerados pela reindexação; não reproduzidos neste doc.
- Históricos (`data/historico/v{1,2,3}_historico_global.json`) — runtime.
- Corpus (`AGENT_CONTEXT.md` dos módulos EAI_00..EAI_10) — fora do projeto.
- `shared/bootstrap.py`, `shared/llm_factory.py`, `shared/tool_runner.py` — documentados no EAI_10 (não modificar).
- `test/teste_rapido.py` — existe na árvore, não revisado.
- `.env` — segredos; só as chaves.
- MLflow / monitoramento — não se aplica (projeto não tem).
- Código do curso (notebooks EAI_01..EAI_10) — fora do projeto.

---

## 8. Conexões com outros módulos

| Módulo / Componente | Conexão |
|---|---|
| `shared/bootstrap.py` | Usado (descoberta da raiz + paths de dados) |
| `shared/llm_factory.py` | Existe no EAI_10; não usado diretamente pelo 04 (LLM via OpenAI SDK/ChatOpenAI) |
| `shared/tool_runner.py` | Importado por compatibilidade; fluxo atual é RAG direto |
| `EAI_10/04_LLMOps` | RAG, query expansion, prompt, gestão de contexto |
| `EAI_10/03_Monitoramento_ML` | (Projeto não monitora drift; próximo passo) |
| `EAI_10/07_FinOps_e_Custos` | Custo de tokens por pergunta (embeddings + LLM) |
| `Projetos/01_Diabetes_MLOps` | (não conecta diretamente) |
| `Projetos/02_Deteccao_Fraudes_MLOps` | Vizinhança MLOps; lá usa shared/llm_factory via deepseek_client |
| `Projetos/03_Sistema_Recomendacao_MLOps` | Também usa shared/bootstrap |
| `EAI_07_AI_Generative` | Origem do projeto; tema RAG/LLM |
| `EAI_09_Agentes_e_MCP` | tool_runner e padrões de agentes (citados pelo assistente nas respostas) |

---

## 9. FAQ (10+)

### 1. Por que Flask e FastAPI?

Flask tem interface HTML (`templates/index.html`); FastAPI expõe REST JSON + Swagger (`/docs`). Ambos usam o mesmo `assistente.py` e as mesmas rotas `/chat`, `/limpar`, `/status`.

### 2. Como escolher v1, v2 ou v3?

Editar a linha de import em `app.py` e `api.py` (comentar as outras).

- v1 = FAISS + pkl.
- v2 = ChromaDB puro.
- v3 = LangChain 1.x/LCEL (mesmo banco da v2).

### 3. v2 e v3 usam o mesmo banco?

Sim — `Especialista_em_AI_New/data/chroma_db/`.

Trocar v2→v3 não exige reindexação.

### 4. Onde estão os índices?

- `Especialista_em_AI_New/data/cache/indice_rag.pkl` (v1).
- `Especialista_em_AI_New/data/chroma_db/` (v2/v3).

Via `bs.get_cache_path()` / `bs.get_chroma_path()`.

Não estão em `04/data/`.

### 5. Quantos chunks tem o corpus?

Após reindexação (dez/2026): 2.502 chunks (EAI_00..EAI_10).

Original: 1.553 (FAISS) / 1.763 (ChromaDB).

### 6. Como reindexar?

- **v1:** rodar o notebook `03_rag_basico` (FAISS) com `device='cpu'` (ou `CUDA_VISIBLE_DEVICES=-1`).
- **v2/v3:** rodar `04_rag_avancado_chromadb/_langchain` no mesmo escopo.

O `PROJETO_BASE` do notebook define o escopo; o resultado deve ficar em `Especialista_em_AI_New/data/...`.

### 7. Por que faiss-cpu teve que ser atualizado?

`faiss-cpu 1.8.0` é incompatível com NumPy 2.x (`ValueError: input not a numpy array`).

Atualizar para `faiss-cpu>=1.9.0` resolve; baixar NumPy quebraria sklearn/scipy/mlflow do `esp_ai`.

### 8. Por que langchain-huggingface deu ModuleNotFoundError: langchain_core.pydantic_v1?

Mistura `langchain-core 1.x` + `langchain-huggingface 0.x`.

Atualizar todos os pacotes LangChain para 1.x.

### 9. Por que o v1 no FastAPI deu 500 fontes[N].arquivo?

`FonteSchema` exige `arquivo`; o v1 não retornava.

Fix: `'arquivo': r.get('arquivo', '')` nas fontes do v1.

### 10. Como rodar via Docker?

Da raiz do EAI_10:

```powershell
docker compose -f Projetos/04_Assistente_Tecnico_IA/docker-compose.yml --profile flask up --build
```

Ou `--profile fastapi`.

O build context é a raiz do EAI_10 (inclui `shared/`).

### 11. O histórico é compartilhado entre usuários?

Sim — memória global por versão (`vX_historico_global.json`), sem distinção de usuário.

`POST /limpar` apaga a da versão ativa.

### 12. Como o RAG evita responder sobre “lista de módulos” com contexto irrelevante?

`_precisa_rag()` detecta perguntas gerais e responde pelo system prompt (que já contém a estrutura dos módulos), sem chamar o RAG.

Exceção: se a pergunta tem como, código, função, algoritmo → usa RAG mesmo assim.

### 13. O que é a query expansion (v2/v3)?

O LLM reformula a pergunta (com consciência do histórico recente) em termos técnicos antes da busca, melhorando o recall.

- **CONTINUAÇÃO:** resolve pronomes.
- **INDEPENDENTE:** ignora o histórico.

### 14. Como testar troca de versão?

Editar `app.py`/`api.py`, reiniciar o servidor, conferir `GET /status` (chunks muda conforme o índice) e `POST /chat`.

### 15. O que é a limitação conhecida do RAG?

O índice é sobre os `AGENT_CONTEXT.md`, não sobre `.py`.

Perguntas de “me mostra o código” retornam resposta gerada pelo LLM (não o código real).

Para código real seria outro índice (`indice_codigo.pkl`).

---

## 10. Tags de Busca

`#rag` `#llm` `#fastapi` `#flask` `#langchain` `#lcel` `#chromadb` `#faiss` `#sentence-transformers` `#deepseek` `#query-expansion` `#memory` `#bootstrap` `#shared` `#docker` `#docker-compose` `#profiles` `#pydantic-v2` `#cuda-sm50` `#faiss-numpy2` `#reindexacao` `#migracao-eai10` `#v1` `#v2` `#v3` `#assistente-tecnico`

---

**Versão:** 2.0 (padrão EAI_10)  
**Módulo pai:** EAI_10_MLOps_LLMOps_AgentOps  
**Submódulo:** Projetos/04_Assistente_Tecnico_IA  
**Última atualização:** Dezembro 2026

---