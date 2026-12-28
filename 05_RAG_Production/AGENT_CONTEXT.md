# AGENT_CONTEXT — 05_RAG_Production

## 1. Resumo Executivo

Este submódulo é a **visão operacional/SRE de RAG**: não repete construção (já coberta em `EAI_07/04_RAG`), e sim como **manter a base de conhecimento atualizada, idempotente, monitorada e dimensionada** em produção. Cobre ingestão contínua, atualização incremental com dedup/ref_count/rollback, monitoramento read-only do ChromaDB real e escalabilidade/custo do vector store.

**Frase-âncora**: *RAG em produção não é "colocar PDF no vetor" — é rodar ingestão N vezes sem duplicar, remover o que saiu (tombstone), medir o índice sem quebrá-lo, e saber que ~99% da latência está no embedding, não no ANN.*

**Números-chave validados (Windows 11 / Python 3.11 / ChromaDB 1.5.9 / `all-MiniLM-L6-v2` ONNX em CPU)**:
- Índice real (`agent_contexts`, app de chat): **2.351 chunks**, 61 `AGENT_CONTEXT.md`, dim **384**, 15,08 MB em disco, ~8,27 MB RAM (vetores+HNSW).
- Monitoramento: `hit@k=0.909`, `precision@k=0.788`, `MRR=0.909`, latência p50/p95 ~342/400 ms, **health 95,3** (saudável), 18 duplicatas (0,77%), 5 docs >5000 chars.
- Latência decomposta: `query_texts` p50 **816,9 ms** vs `query_embeddings` p50 **4,99 ms** → **~99% é embedding da query**.
- ANN sintético (vetores aleatórios): p50 `2,25 ms` (100) → `5,31 ms` (20.000) — estabiliza.
- Filtro metadata `where`: +1,3 ms; `where_document` (texto): ~18,4 ms (4× mais lento).
- Ingestão (store puro, batch 1000): **844,4 it/s**; em produção o gargalo real é o **encode** (~0,1–0,8 s/chunk em CPU).
- Custo: local R$ 0 até 100k; pgvector só compensa em >1M; managed US$ 70–3000/mês.

## 2. Estrutura de Arquivos

05_RAG_Production/   
├── AGENT_CONTEXT.md   
├── README.md   
├── 01_ingestao_continua.ipynb   
├── 02_atualizacao_incremental.ipynb   
├── 03_monitoramento_de_retrieval.ipynb   
└── 04_escalabilidade_vector_store.ipynb   

**Artefatos gerados (em `data/`)**:
- `data/rag_ingestion/` — workspace didático do nb 01 (corpus, store local TF-IDF, `ingestion_state.json`)
- `data/rag_ingestion_incr/` — workspace didático do nb 02 (corpus, `chunk_store` global, snapshots v1/v2/v3)
- `data/rag_monitoring/baseline.json` — baseline de monitoramento do nb 03 (hit@k, MRR, latência, health, n_docs)
- `data/rag_scaling_test/` — coleções sintéticas descartáveis do nb 04
- `data/chroma_db/` — **ChromaDB real** do app de chat (coleção `agent_contexts`), lido **somente leitura** nos nb 03/04

## 3. Glossário PT/EN

| PT | EN | Definição curta |
|---|---|---|
| Ingestão contínua | Continuous ingestion | Rodar ingestão repetidamente de forma idempotente |
| Ingestão incremental | Incremental update | Processar só o que mudou (diff por hash) |
| Content-addressed | Content-addressed | Identificar chunk/doc pelo hash de conteúdo |
| Manifesto/estado | Ingestion state | Fonte de verdade (doc_hash, chunks, status, timestamps) |
| Tombstone | Tombstone | Marca de documento removido (`status=deleted`, `deleted_at`) |
| Deduplicação global | Global dedup | Um vetor por `chunk_hash`, com `ref_count` |
| Órfão | Orphan chunk | Hash com `ref_count=0` → remover do store |
| Snapshot/rollback | Snapshot/rollback | Salvar/restaurar corpus + manifesto + store |
| Health check de índice | Index health check | Duplicatas, vazios/curtos, completude de metadata |
| hit@k / precision@k / MRR | Retrieval metrics | Medem qualidade de recuperação |
| Drift de índice | Index drift | Mudança vs baseline (count, hit@k, MRR, latência) |
| Baseline | Baseline | Referência persistida para detectar regressão |
| ANN | Approximate Nearest Neighbor | Busca vetorial aproximada (HNSW/IVF) |
| HNSW | Hierarchical Navigable Small World | Índice de grafos para ANN |
| Embedding da query | Query embedding | `encode(query)` — domina a latência em CPU |
| Multi-tenant | Multi-tenancy | Uma coleção + filtro vs uma coleção por tenant |
| pgvector | pgvector | Extensão de vetores no Postgres (HNSW/IVFFlat) |

## 4. Padrões do Submódulo

- Setup canônico `shared.bootstrap` + `load_dotenv(..., override=True)` (lição do `04_LLMOps`: variável de ambiente do Windows pode sobrescrever `.env`).
- **Isolamento do índice real**: `data/chroma_db/` (app de chat) é **somente leitura** nos nb 03/04; testes didáticos em `data/rag_ingestion*/` e `data/rag_scaling_test/`.
- **`collection.count()` para totais**; `collection.get(limit=...)` é amostra e pode truncar (lição: `limit=1000` ≠ 2.351).
- **Leitura paginada** para health check completo (`get(limit=batch, offset=...)`).
- **Chunking determinístico** no incremental: `chunk_id = "<doc>::c<idx>"`, `chunk_hash = sha256(texto)[:16]`, `doc_hash = sha256(normalizado)[:16]`.
- **`SentenceTransformer(..., device="cpu")`** (ou `CUDA_VISIBLE_DEVICES=-1`) — a GPU 930M (`sm_50`) não é compatível com o PyTorch CUDA atual (`sm_70+`).
- **1 chamada curta de LLM** por notebook de insight (`temperature=0.2`, `max_tokens≈250`), resto local.

## 5. Notebooks — Contexto Detalhado (números reais)

### 5.1 `01_ingestao_continua.ipynb`
- Corpus v1: 5 docs; chunking determinístico; `LocalVectorStore` TF-IDF.
- v1: `docs_novos=5`, `chunks_embeddados=5`, store=5.
- v2 (1 alterado, 1 novo, 1 removido, 1 duplicado): `docs_alterados=1`, `novos=2`, `ignorados=3`, `removidos=1`, `chunks_embeddados=3`, `chunks_removidos=1`, store=6; economia de embedding 50%.
- Lição: com 1 chunk/doc, "reutilizado" fica 0 (doc alterado muda o único chunk); docs iguais são "ignorados" inteiros.

### 5.2 `02_atualizacao_incremental.ipynb`
- Schema v2: `documents` + `chunk_store` global com `ref_count`; snapshots.
- v1: 7 docs → `chunks_embeddados=9`, `reused_global=1` (`garantia` + `garantia_copia`, ref_count=2), unique=9, refs=10.
- v2: `alterados=2`, `novos=1`, `removidos=2`, `ignorados=3`, `embeddados=3`, `reused_doc=3`, `órfãos=3`, unique=9. FAQ: `c000/c001` reutilizados, `c002` ALTERADO.
- v3: `novos=1` (`politica_v2_copia`), `removidos=1` (`garantia` → órfão), `embeddados=0`, `reused_global=2`, `órfãos=1`, unique=8, refs=10.
- Idempotência: re-execução → zero mudanças, `ignorados=6`, unique=8.
- Rollback: `v1` (7 docs, 9 hashes) ↔ `v3` (6 docs, 8 hashes) restaura corpus+estado+store.
- Lição: `ref_count` recalculado por varredura dos docs ativos; órfão só morre quando ref=0; snapshot precisa corpus+manifesto+store.

### 5.3 `03_monitoramento_de_retrieval.ipynb`
- ChromaDB real read-only: 1 coleção `agent_contexts`, `count=2351`, 15,08 MB, metadata keys `['arquivo','modulo','modulo_prefixo','titulo']`.
- Health check (todos os 2351): `avg_len=460`, `p95_len=1653`, `n_duplicatas=18` (0,77%), `n_muito_longos=5`, `completude_meta=1.0`.
- Golden set leve (11 queries com keywords): `hit@k=0.909`, `precision@k=0.788`, `MRR=0.909`; backend `chromadb`; 1 miss (`FastAPI endpoint...` caiu em EAI_02).
- Latência: p50 ~342 ms, p95 ~400 ms (depois do ONNX quente; cold start ~747 ms).
- Health score **95,3** (`saudável`); penalidades: latência 0,083, duplicatas 0,154, resto 0.
- Baseline/drift: `delta_count_pct=0.000`, `delta_hit_k=+0.034` (golden set 8→11), sem alertas.
- Payload Prometheus: `rag_retrieval_*`, `rag_index_docs=2351`, `rag_index_health=95.3`.

### 5.4 `04_escalabilidade_vector_store.ipynb`
- Estado: 2351 chunks, dim 384, 15,08 MB disco, ~8,27 MB RAM (vetores 3,44 + HNSW ~4,82). Extrapolação: 1M → ~3,5 GB com HNSW+overhead.
- **Latência decomposta**: `query_texts` p50 816,9 ms vs `query_embeddings` p50 4,99 ms → **~99% é embedding**.
- ANN sintético (random 384d): `n=100→p50 2,25 ms`; `1k→5,06`; `5k→5,31`; `20k→5,31` (estabiliza; ingest 20k ~34 s).
- Filtros: sem filtro 4,69 ms; `where modulo_prefixo=EAI_10` 6,05 ms; `where_document contains drift` 18,40 ms. Amostra 1000 não continha EAI_10 (0/1000) mas o filtro funcionou no índice inteiro.
- Multi-tenant: 1×2500 p50 5,53 ms vs 5×500 p50 6,51 ms; `list_collections` (10) 7,73 ms.
- Ingestão store puro: batch 10→146,5 it/s; 100→522,6; 500→734,8; 1000→**844,4 it/s**.
- Custo (ordem de grandeza): local 0 até 100k; pgvector 0 até 100k e ~50 em 1M; Qdrant self-hosted ~100; managed 70/100k → 300/1M → ~3000/10M.
- DDL pgvector gerado (read-only no ChromaDB; não migra).

## 6. Erros Comuns / Armadilhas (todas vivenciadas)

1. **GPU 930M (`sm_50`) incompatível com PyTorch CUDA atual (`sm_70+`)** → `AcceleratorError: no kernel image`. Fix: `SentenceTransformer(..., device="cpu")` ou `CUDA_VISIBLE_DEVICES=-1`.
2. **OpenTelemetry 1.46 quebra `chromadb`** (`_ExtendedAttributes` removido) → `ImportError`. Fix: alinhar `opentelemetry-*` em **1.44.0** (e reiniciar kernel).
3. **`or []` em `numpy.ndarray`** (`embeddings` do ChromaDB) → `ValueError: truth value of an array is ambiguous`. Fix: `is not None and len(...)>0` + `hasattr(x, "shape")`.
4. **`limit=1000` ≠ total**: health check e `rag_index_docs` usaram 1000 em vez de 2351. Fix: `collection.count()` para total; paginar `get(offset=...)` para health completo.
5. **Latência dominada pelo embedding (~99%)**, não pelo ANN (~5 ms). Não troque de vector store para resolver latência; invista em embedding (GPU/modelo menor/cache de query embedding/warm-up).
6. **Cold start do ONNX** (747→400→342 ms entre execuções). Fix: warm-up na subida + `keep-warm`.
7. **`where_document` (full-text) é ~4× mais lento que `where` (metadata)**. Para "contém" textual frequente, considerar BM25/híbrido ou índice de metadata no SQL.
8. **Filtro seletivo + `n_results` pequeno reduz recall**; e seletividade pode virar pós-filtro. Meça com/sem filtro e ajuste `n_results`.
9. **Multi-tenant: 1 coleção + `where tenant` vs N coleções** — trade-off de isolamento × overhead; cross-tenant vira loop.
10. **Chunking não determinístico quebra incremental**; `chunk_id` por posição não detecta inserção no meio (reuso cai).
11. **Sem `ref_count`, dedup global vira lixo**; limpar órfãos só com `ref_count==0`; recalcular ref por varredura após restore.
12. **Rollback precisa corpus + manifesto + store**; snapshot sem corpus não é rollback; reconstruir store a partir do `chunk_store`.
13. **Idempotência precisa ser testada** (2ª execução → 0 mudanças).
14. **`collection.get()` sem paginação trunca**; `count()` para totais.
15. **Batch grande = pico de memória**; gargalo real da ingestão é o encode.
16. **HNSW params (`M`, `efConstruction`, `efSearch`)**: trade-off recall×latência×memória; random vectors medem latência, não recall.
17. **pgvector exige Postgres tunado** (`maintenance_work_mem`, `ef_search`, `EXPLAIN ANALYZE`).
18. **Embeddings só comparáveis com mesmo modelo/versão**; registrar versão do embedder; trocar modelo → reindexar.
19. **Backup do ChromaDB com app parado** (SQLite + segmentos; snapshot consistente).
20. **Nunca modificar o índice real durante testes** (use `data/rag_scaling_test/`); leitura concorrente pode dar lock transitório no SQLite.
21. **`AuthenticationError` mesmo com chave válida no `.env`** (lição do `04_LLMOps`): variável de ambiente do Windows sobrescreve `.env`; `override=True` ou remover do SO/reiniciar kernel.
22. **Sample aleatório não cobre adversariais** (lição do `04_LLMOps/03`): estratificar.
23. **Paraphrase inflation** (lição do `04_LLMOps/04`): `n` nominal > `n` efetivo independente; reportar `n_efetivo`.
24. **`except Exception: return "ERROR"` esconde causa** (`APIStatusError`/`AuthenticationError`/429).
25. **Gasto explosivo de tokens** (lição do `04_LLMOps`): loop de agente com histórico/tool results grandes; truncar histórico e monitorar uso.

## 7. O que não está aqui

- Construção de RAG (embeddings, chunking strategies, LangChain/LlamaIndex, reranking) → `EAI_07/04_RAG`
- Runtime de agente, memória, permissões, traces, evals contínuas → `06_AgentOps`
- Custo por token / FinOps → `07_FinOps_e_Custos`
- Deploy Docker/registry → `02_ML_Production`
- Migração efetiva para pgvector/Qdrant (o nb 04 gera DDL e custo; a execução é exercício)

## 8. Conexões com outros módulos

**Vem de**: `EAI_07/04_RAG` (construção), `05_RAG_Production/01–02` (ingestão incremental), `04_LLMOps` (versionamento, cache, A/B, deploy), `02_ML_Production` (padrões de app/deploy).
**Vai para**: `06_AgentOps` (RAG é ferramenta do agente; traces/evals), `07_FinOps_e_Custos` (custo de embedding/vector store/consulta), capstone MCP.

**App de chat do projetão como case study**: coleção `agent_contexts` (2.351 chunks de 61 `AGENT_CONTEXT.md`), lida **somente leitura**; baseline em `data/rag_monitoring/baseline.json`; health 95,3; hit@k 0.909.

## 9. FAQ

**P1. Por que não repetir `EAI_07/04_RAG`?** Aquele módulo é "como construir"; este é "como operar" (idempotência, tombstones, monitoramento online, escala/custo).
**P2. Por que `chunks_reutilizados=0` no nb 01?** 1 chunk/doc; doc alterado muda o único chunk; docs iguais são "ignorados" inteiros.
**P3. Por que o nb 03 lê só 1000?** `get(limit=1000)` é amostra; `count()` dá o total (2.351). Corrigido com `TOTAL_DOCS` e (opcional) fetch paginado.
**P4. Por que a latência é ~800 ms?** É o embedding da query em CPU (ONNX). ANN puro é ~5 ms. Em GPU compatível ou com query embedding cacheado, cai muito.
**P5. Por que `where_document` é mais lento?** Full-text não é índice invertido de produção; para "contém" frequente, BM25/híbrido ou SQL.
**P6. Quando migrar de ChromaDB local?** Quando precisar multi-tenant isolado, réplicas, backup/PITR, alta QPS, ou >~1M vetores; até 100k, local/pgvector é mais barato.
**P7. Como tratar a GPU 930M?** Forçar CPU (`device="cpu"`/`CUDA_VISIBLE_DEVICES=-1`); para GPU real, ambiente com PyTorch compatível com `sm_50` (ou hardware novo).
**P8. Como evitar o erro do OpenTelemetry?** Fixar `opentelemetry-*==1.44.0` no ambiente; após mudar, reiniciar kernel.
**P9. O que medir continuamente?** p95 ponta a ponta separando embedding/ANN, throughput de ingestão, CPU/RAM, disco por tenant, erros, tempo de rebuild, hit@k/MRR no golden set, drift vs baseline.
**P10. Como atualizar os `AGENT_CONTEXT.md` novos sem duplicar?** Usar o padrão do nb 02 (dedup por `chunk_hash`, `ref_count`, tombstone, snapshot) — ou reindexar do zero com backup do `data/chroma_db/`.

## 10. Tags de Busca

`rag-production` `ingestao-continua` `incremental` `content-addressed` `chunk-hash` `doc-hash` `dedup-global` `ref-count` `tombstone` `orfao` `snapshot` `rollback` `idempotencia` `chromadb` `read-only` `health-check` `hit-at-k` `precision-at-k` `mrr` `golden-set-leve` `baseline` `drift` `prometheus` `ann` `hnsw` `embedding-query` `latencia` `cold-start` `multi-tenant` `pgvector` `qdrant` `custo` `gpu-sm50` `opentelemetry-1-44`

---

**Versão**: 1.0
**Módulo pai**: EAI_10_MLOps_LLMOps_AgentOps
**Submódulo**: 05_RAG_Production
**Última atualização**: 2026-12-15

---