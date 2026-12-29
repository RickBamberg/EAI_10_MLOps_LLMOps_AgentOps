"""
Testa se existe padrão de co-compra real na base (acima do que se
esperaria por puro acaso), antes de continuar ajustando o v2.

Calcula, para os pares de produtos mais frequentemente comprados juntos,
o "lift" = (co-ocorrência observada) / (co-ocorrência esperada por acaso).
lift > 1 = padrão real; lift ~ 1 = ruído/aleatório.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from itertools import combinations
from collections import Counter
from core.data_loader import load_transacoes

df = load_transacoes()
n_clientes = df["cliente_id"].nunique()

compras_por_cliente = df.groupby("cliente_id")["produto_id"].apply(set)
freq_produto = df.groupby("produto_id")["cliente_id"].nunique()

pares_contagem = Counter()
for produtos in compras_por_cliente:
    for par in combinations(sorted(produtos), 2):
        pares_contagem[par] += 1

resultados = []
for (p1, p2), observado in pares_contagem.items():
    esperado = (freq_produto[p1] * freq_produto[p2]) / n_clientes
    lift = observado / esperado if esperado > 0 else float("nan")
    resultados.append((p1, p2, observado, round(esperado, 1), round(lift, 2)))

df_lift = pd.DataFrame(resultados, columns=["produto_1", "produto_2", "observado", "esperado_acaso", "lift"])
df_lift = df_lift.sort_values("lift", ascending=False)

print("=== Top 15 pares com MAIOR lift (padrão de co-compra mais forte que o acaso) ===")
print(df_lift.head(15).to_string(index=False))

print("\n=== Top 15 pares com MENOR lift (mais raros que o acaso, ou repulsão) ===")
print(df_lift.tail(15).to_string(index=False))

print(f"\nLift médio geral: {df_lift['lift'].mean():.2f}")
print(f"% de pares com lift > 1.5: {(df_lift['lift'] > 1.5).mean():.1%}")
print(f"% de pares com lift entre 0.8 e 1.2 (~ruído): {df_lift['lift'].between(0.8, 1.2).mean():.1%}")
