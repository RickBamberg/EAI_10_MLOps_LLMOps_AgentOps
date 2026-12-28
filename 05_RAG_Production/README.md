# 05 — RAG em Produção

> **RAG em produção não é "colocar PDF no vetor".** É rodar ingestão N vezes sem duplicar, remover o que saiu (tombstone), medir o índice sem quebrá-lo, e saber que ~99% da latência está no embedding — não no ANN.

## Por que este submódulo existe

O `EAI_07/04_RAG` ensina a **construir** RAG (embeddings, chunking, ChromaDB, LangChain, LlamaIndex, reranking, avaliação offline). Este submódulo é a visão de **operação/SRE**: como a base de conhecimento fica atualizada, idempotente, monitorada e dimensionada.

| Construir (EAI_07/04) | Operar (este submódulo) |
|---|---|
| Estratégias de chunking | Contrato determinístico p/ diff incremental |
| Avaliação offline | Monitoramento online + baseline/drift |
| Usar ChromaDB | Escalar, filtrar, multi-tenant, custear |
| Reranking/híbrido | Latência/custo de infra do vector store |

## O que você vai ver

| Notebook | Camada | O que faz |
|---|---|---|
| **01 — Ingestão contínua** | Base | Manifesto + diff + idempotência + tombstone (store local fallback) |
| **02 — Atualização incremental** | Consistência | Dedup global por `chunk_hash`, `ref_count`, lifecycle, snapshots/rollback |
| **03 — Monitoramento de retrieval** | Observabilidade | Leitura **read-only** do ChromaDB real: hit@k, MRR, latência, health, drift vs baseline |
| **04 — Escalabilidade** | Capacidade/custo | Separa embedding vs ANN, escala sintética, filtros, multi-tenant, custo, DDL pgvector |

## Setup

- `esp_ai` (ou ambiente EAI_10). **Fixar `opentelemetry-*==1.44.0`** (evita `ImportError: _ExtendedAttributes` no `chromadb`); após mudar, reiniciar o kernel.
- `.env` com `LLM_PROVIDER=deepseek`, `LLM_MODEL=deepseek-chat`, `DEEPSEEK_API_KEY`; usar `load_dotenv(..., override=True)`.
- **GPU**: a GeForce 930M (`sm_50`) não é compatível com o PyTorch CUDA atual (`sm_70+`); usar `SentenceTransformer(..., device="cpu")` ou `CUDA_VISIBLE_DEVICES=-1`.
- `chromadb` 1.5.9; `sentence-transformers`/`all-MiniLM-L6-v2` (ONNX) em CPU.
- **`data/chroma_db/` é somente leitura** nos nb 03/04 (coleção `agent_contexts` do app de chat).

## Como usar

Run All em ordem `01 → 02 → 03 → 04`. Pré-requisitos: `EAI_07/04_RAG` e `05_RAG_Production/01–02`. Cada notebook termina em **Validação**. Tempo: nb 01/02 ~10–20 s; nb 03 ~10–20 s (1 chamada LLM curta); nb 04 ~30–60 s (sintéticos + 1 chamada LLM curta).

## Resultados validados

- **01**: v1 `5 docs/5 chunks`; v2 `1 alt/2 novos/3 ignorados/1 removido`, economia 50%.
- **02**: v1 `7 docs→9 hashes, ref=2`; v2 `3 embeddados, 3 reused_doc, 3 órfãos, 9 únicos`; v3 `0 embeddados, 2 reused_global, 1 órfão, 8 únicos`; idempotência zero; rollback v1↔v3.
- **03**: `agent_contexts` **2.351 chunks** (15,08 MB); `hit@k=0.909`, `precision@k=0.788`, `MRR=0.909`; latência p50/p95 ~342/400 ms; **health 95,3**; 18 duplicatas; baseline/drift sem alertas.
- **04**: `query_texts` **816,9 ms** vs `query_embeddings` **4,99 ms** (~99% embedding); ANN 20k p50 **5,31 ms**; filtro metadata +1,3 ms; `where_document` ~18,4 ms; ingestão batch 1000 **844,4 it/s**; local R$ 0 até 100k; managed 70–3000/mês.

## Armadilhas conhecidas

- **GPU 930M (`sm_50`)** → `AcceleratorError`; usar `device="cpu"`.
- **OpenTelemetry 1.46** quebra `chromadb`; fixar `1.44.0`.
- **`or []` em `numpy.ndarray`** (`embeddings`) → `ValueError`; usar `is not None and len>0` + `shape`.
- **`limit=1000` ≠ total**; usar `count()` e paginar `get(offset=...)`.
- **Latência ~99% embedding**, ~1% ANN; não trocar de store para “resolver latência”.
- **`where_document` 4× mais lento** que `where` metadata.
- **Multi-tenant**: 1 coleção + filtro vs N coleções (overhead/isolamento).
- **Chunking não determinístico** quebra incremental; `chunk_id` por posição não detecta inserção no meio.
- **Sem `ref_count`**, dedup global vira lixo; limpar órfãos só com ref=0.
- **Rollback** precisa corpus + manifesto + store.
- **Idempotência** deve ser testada (2ª execução = 0 mudanças).
- **pgvector** exige Postgres tunado; **embeddings** só comparáveis com mesmo modelo/versão.
- **Backup** do ChromaDB com app parado; testes isolados em `data/rag_scaling_test/`.
- **Cold start** do ONNX (~747→342 ms); warm-up/keep-warm.
- **`.env` vs variável do Windows** → `AuthenticationError`; `override=True` ou remover do SO/reiniciar kernel.

## Próximos passos

`06_AgentOps` (runtime, memória, permissões, traces, evals contínuas), `07_FinOps_e_Custos` (custo por token/consulta), capstone MCP com observabilidade + evals + FinOps.

---

**Versão**: 1.0 · **Última atualização**: 2026-12-15

---