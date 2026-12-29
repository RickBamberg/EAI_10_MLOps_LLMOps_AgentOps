from v3.assistente import _get_vectorstore

vs = _get_vectorstore()

pergunta_original = 'O que é o formato DSML do DeepSeek?'
query_expandida   = 'Definição e funcionamento do formato DSML (DeepSeek Markup Language)'

for label, query in [('ORIGINAL', pergunta_original), ('EXPANDIDA', query_expandida)]:
    print(f"\n=== {label}: {query!r} ===")
    pares = vs.similarity_search_with_score(query, k=5)
    for doc, dist in pares:
        score = 1.0 - (dist / 2.0)
        print(f"  [{score:.3f}] {doc.metadata.get('titulo', '?')}")