"""
Testa o fluxo completo do RAG manualmente:
  1. Query expansion
  2. Busca semântica
  3. Mostra os chunks retornados + scores
"""
import sys
from pathlib import Path

# Aponta para a pasta da v2 (ou v3, se preferir)
PROJECT_ROOT = Path(__file__).resolve().parents[1]   # 04_Assistente_Tecnico_IA
sys.path.insert(0, str(PROJECT_ROOT / "v3"))

from v3.assistente import (
    _get_indice,
    _get_modelo_emb,
    _expandir_query,
    _precisa_rag,
)

# ── Pergunta a testar ────────────────────────────────────────────────────
pergunta = "O que é o formato DSML do DeepSeek?"

print(f"\n{'='*70}")
print(f"PERGUNTA: {pergunta}")
print(f"{'='*70}\n")

# 1. Verifica se o RAG é necessário
usar_rag = _precisa_rag(pergunta)
print(f"[1] _precisa_rag: {usar_rag}")

# 2. Abre o banco
col = _get_indice()
if col is None:
    print("[2] ❌ collection é None — banco não abriu!")
    sys.exit(1)
print(f"[2] ✅ collection aberta: {col.count()} chunks")

# 3. Query expansion
qe = _expandir_query(pergunta)
print(f"[3] query original : {pergunta!r}")
print(f"[3] query expandida: {qe!r}")

# 4. Busca com a query EXPANDIDA (como o assistente faz)
print(f"\n[4] Busca com query EXPANDIDA:")
emb = _get_modelo_emb().encode([qe], normalize_embeddings=True).tolist()
raw = col.query(query_embeddings=emb, n_results=5, include=['documents','metadatas','distances'])
for doc, meta, dist in zip(raw['documents'][0], raw['metadatas'][0], raw['distances'][0]):
    score = 1.0 - (dist / 2.0)
    titulo = meta.get('titulo', '?')
    modulo = meta.get('modulo', '?')
    print(f"     [{score:.3f}] {modulo} / {titulo}")

# 5. Busca com a query ORIGINAL (sem expansão)
print(f"\n[5] Busca com query ORIGINAL (sem expansão):")
emb2 = _get_modelo_emb().encode([pergunta], normalize_embeddings=True).tolist()
raw2 = col.query(query_embeddings=emb2, n_results=5, include=['documents','metadatas','distances'])
for doc, meta, dist in zip(raw2['documents'][0], raw2['metadatas'][0], raw2['distances'][0]):
    score = 1.0 - (dist / 2.0)
    titulo = meta.get('titulo', '?')
    modulo = meta.get('modulo', '?')
    print(f"     [{score:.3f}] {modulo} / {titulo}")

# 6. Simula o filtro score_min=0.45 (usado no assistente)
print(f"\n[6] Simulação do filtro score_min=0.45 (query expandida):")
aprovados = [(1.0 - d/2.0) for d in raw['distances'][0] if (1.0 - d/2.0) >= 0.45]
print(f"     {len(aprovados)} chunks passariam do filtro")
for s in aprovados:
    print(f"     [{s:.3f}] ✅")

# 7. O que o LLM veria como contexto
print(f"\n[7] Contexto que seria enviado ao LLM (top 3):")
if raw['documents'][0]:
    for i, (doc, meta) in enumerate(zip(raw['documents'][0][:3], raw['metadatas'][0][:3]), 1):
        print(f"\n--- Chunk {i} ---")
        print(f"  {meta.get('modulo', '?')} / {meta.get('titulo', '?')}")
        print(f"  {doc[:200]}...")
        