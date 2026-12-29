# 🤖 04_Assistente_Tecnico_IA — Assistente com RAG (Flask + FastAPI, 3 backends)

Aplicação de chat que responde perguntas técnicas sobre os módulos do curso (EAI_00..EAI_10) usando RAG semântico sobre os `AGENT_CONTEXT.md`. Dois servidores (Flask HTML e FastAPI REST/Swagger) e três versões de backend: FAISS (v1), ChromaDB puro (v2) e LangChain 1.x/LCEL (v3).

---

## 1. Pitch

Construir um assistente técnico de verdade: indexar a documentação do curso em chunks, vetorizar com `all-MiniLM-L6-v2`, recuperar top-k por similaridade e injetar o contexto no prompt antes do LLM responder — com memória conversacional, query expansion e duas interfaces (chat HTML no Flask, REST no FastAPI).

As três versões mostram a evolução do backend:

**FAISS + pkl → ChromaDB → LangChain/LCEL.**

---

## 2. O que você vai ver

| Componente | Arquivo | O que faz |
|---|---|---|
| Servidor Flask | `app.py` | Interface HTML de chat; rotas `/`, `POST /chat`, `POST /limpar`, `GET /status` |
| Servidor FastAPI | `api.py` | REST JSON + Swagger (`/docs`); mesmas rotas com Pydantic v2 |
| v1 FAISS | `v1/assistente.py` | Índice FAISS + `indice_rag.pkl`; sem query expansion |
| v2 ChromaDB | `v2/assistente.py` | ChromaDB persistente + query expansion com histórico |
| v3 LangChain | `v3/assistente.py` | ChromaDB via LangChain 1.x/LCEL (`PromptTemplate \| ChatOpenAI \| StrOutputParser`) |
| Interface | `templates/index.html` | Chat dark mode, painel de fontes, polling de status |
| Docker | `Dockerfile`, `docker-compose.yml` | Profiles `flask` (5000) e `fastapi` (8000) |
| Docs | `docs/arquitetura.md`, `evolucao.md`, `mlops.md` | Notas de arquitetura/evolução |
| QA | `test/teste_dsml.py`, `test/teste_manual.py` | Testes manuais do fluxo RAG |

### As 3 versões

| Versão | Backend | Banco | Chunks | Query Expansion |
|---|---|---|---:|---|
| v1 | FAISS + pkl | `data/cache/indice_rag.pkl` | 2.502 | Não |
| v2 | ChromaDB puro | `data/chroma_db/` | 2.502 | Sim |
| v3 | LangChain 1.x / LCEL | Mesmo `chroma_db/` | 2.502 | Sim (LCEL) |

---

## 3. Setup

### 3.1 Preparar o ambiente

```powershell
conda activate esp_ai
cd EAI_10_MLOps_LLMOps_AgentOps\Projetos\04_Assistente_Tecnico_IA

pip install -r requirements.txt
```

### 3.2 Configurar o `.env`

O arquivo `.env` deve ficar na raiz do projeto ou no nível que contém `shared/`.

```env
DEEPSEEK_API_KEY=sk-...
LLM_MODEL=deepseek-chat
LLM_PROVIDER=deepseek
```

### 3.3 Dependências do ambiente (`esp_ai`)

- `faiss-cpu>=1.9.0` (NumPy 2.x; o 1.8.0 quebra com `input not a numpy array`).
- **LangChain 1.x:** `langchain`, `langchain-core`, `langchain-community`, `langchain-chroma`, `langchain-openai`, `langchain-huggingface`.
  - A versão 0.x quebra com `langchain_core.pydantic_v1`.
- `sentence-transformers`
- `chromadb`
- `fastapi`
- `flask`
- `openai`
- `python-dotenv`

### 3.4 Dados compartilhados

Os dados ficam fora do projeto, em `Especialista_em_AI_New/data/`:

- `cache/indice_rag.pkl`
- `chroma_db/`
- `historico/`

Os caminhos são acessados via `shared/bootstrap`.

---

## 4. Como usar

### 4.1 Escolher a versão

Editar a linha ativa em `app.py` e `api.py`:

```python
# from v1.assistente import responder, limpar_historico, esta_pronto, info_indice
# from v2.assistente import responder, limpar_historico, esta_pronto, info_indice
from v3.assistente import responder, limpar_historico, esta_pronto, info_indice
```

### 4.2 Subir os servidores

**Flask (HTML) — localhost:5000**

```powershell
python app.py
```

**FastAPI (REST + Swagger) — localhost:8000**

```powershell
uvicorn api:app --port 8000 --reload
```

### 4.3 Testar

```powershell
$body = @{ pergunta = "O que é RAG?" } | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/chat" -Method Post -Body $body -ContentType "application/json"

Invoke-RestMethod http://127.0.0.1:8000/status

Invoke-RestMethod -Uri "http://127.0.0.1:8000/limpar" -Method Post
```

### 4.4 Reindexação

**Sempre em CPU**, pois a GPU GeForce 930M (sm_50) é incompatível.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
```

Notebooks utilizados:

| Versão | Notebook | Resultado |
|---|---|---|
| v1 | `03_rag_basico` | Gera `data/cache/indice_rag.pkl` |
| v2/v3 | `04_rag_avancado_chromadb` / `04_rag_avancado_langchain` | Gera `data/chroma_db/` |

**Importante:** reindexar com o mesmo `PROJETO_BASE` para FAISS e ChromaDB. Caso contrário, v1 e v2/v3 divergem.

O `PROJETO_BASE` atual aponta para o nível que contém `shared/` (`Especialista_em_AI_New`).

### 4.5 Docker

Executar a partir da raiz do EAI_10, pois o build context precisa incluir `shared/`.

**Flask:**

```powershell
docker compose -f Projetos\04_Assistente_Tecnico_IA\docker-compose.yml --profile flask up --build
```

**FastAPI:**

```powershell
docker compose -f Projetos\04_Assistente_Tecnico_IA\docker-compose.yml --profile fastapi up --build
```

Volumes:

- `Especialista_em_AI_New/data:/app/data`
- `.env:/app/.env`

---

## 5. Resultados validados (dezembro/2026)

| Item | Resultado |
|---|---|
| Corpus | 2.502 chunks (EAI_00..EAI_10); original 1.553/1.763 |
| v1 `/chat` | 200 no Flask e FastAPI; 5 fontes, `arquivo: ""`, score ~0,47–0,56 |
| v2 `/chat` | 200; 5 fontes, arquivo preenchido, score ~0,84–0,85; query expansion |
| v3 `/chat` | 200; 5 fontes com arquivo; resposta via LCEL (`ChatPromptTemplate \| ChatOpenAI \| StrOutputParser`) |
| `/status` | `pronto: true`, `rag: "carregado"`, `chunks` = total do índice |
| `/limpar` | Apaga `vX_historico_global.json` da versão ativa |
| Memória | 20 mensagens; histórico global por versão |

---

## 6. Armadilhas conhecidas

| Armadilha | Sintoma | Fix |
|---|---|---|
| GPU GeForce 930M (sm_50) | `AcceleratorError: no kernel image` | `SentenceTransformer(..., device='cpu')` ou `CUDA_VISIBLE_DEVICES=-1` |
| `faiss-cpu` 1.8.0 × NumPy 2.x | `ValueError: input not a numpy array` no `idx.add` | `pip install -U "faiss-cpu>=1.9.0"`; não baixar NumPy |
| LangChain 0.x + 1.x misturado | `ModuleNotFoundError: langchain_core.pydantic_v1` | Atualizar todos os pacotes LangChain para 1.x |
| `api.py` importa `flask.jsonify` | `/status` no FastAPI falha | Remover import; retornar `info_indice()` |
| v1 sem arquivo nas fontes | FastAPI 500 `ResponseValidationError` | `'arquivo': r.get('arquivo', '')` no v1 |
| Paths `04/data/...` | Cache RAG não encontrado; `No such file...` | Usar `bs.get_cache_path()` / `bs.get_chroma_path()` / `bs.get_historico_path()` |
| v3 grava histórico no arquivo da v2 | Histórico misturado | `v3_historico_global.json` |
| `load_dotenv` sem `override=True` | `AuthenticationError` com chave válida | `override=True` + procurar `.env` do projeto/EAI_10 |
| Docker build context errado | `ModuleNotFoundError: shared` | Build context = raiz do EAI_10 |
| `_pronto=true` com chunks=0 | `/status` enganoso | Opcional: marcar `_pronto` só com índice carregado |
| Histórico global compartilhado | Respostas anteriores aparecem no `/chat` | Esperado (memória global por versão); `/limpar` apaga |
| Reindexar só um banco | v1 e v2/v3 divergem | Reindexar FAISS e ChromaDB no mesmo escopo |

Detalhes completos em `AGENT_CONTEXT.md`, seção 6.

---

## 7. Próximos passos

- **Monitoramento de drift/qualidade do RAG:** embedding drift, recall em queda — alinhado ao EAI_10/03.
- **Avaliação de RAG:** faithfulness, context precision e context recall.
- **Higiene:** revisar `test/teste_rapido.py` (não revisado); renomear `test/` para `tests/` se padronizar com os outros projetos.
- **Preencher arquivo na v1:** enriquecer metadados do FAISS na indexação.
- **`tool_runner`:** mover o import para um ponto explícito (hoje é import de compatibilidade não usado).
- **`shared/llm_factory`:** adotar como camada padrão (hoje v1/v2 usam OpenAI SDK direto e v3 usa ChatOpenAI por causa do LCEL).
- **Ajustar `temperature` e `max_tokens`** por provider.
- **Custo por pergunta (FinOps):** estimativa por tokens.

---

## Informações do documento

| Campo | Valor |
|---|---|
| Versão | 2.0 (padrão EAI_10) |
| Módulo pai | `EAI_10_MLOps_LLMOps_AgentOps` |
| Submódulo | `Projetos/04_Assistente_Tecnico_IA` |
| Última atualização | Dezembro 2026 |

---