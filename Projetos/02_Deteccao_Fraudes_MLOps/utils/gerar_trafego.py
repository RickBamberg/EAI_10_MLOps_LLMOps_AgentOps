"""
Gerador de tráfego para as APIs v2 e v3

Envia para a API transações reais do dataset, de clientes COMPLETOS e em ordem de
`step`. Com isso as features calculadas pela API (principalmente na v3, que guarda o
histórico do cliente) ficam parecidas com as do treino, e o monitor tem volume para
comparar.

Cenários:
  normal : transações como estão no dataset (esperado: pouco ou nenhum drift na v3)
  drift  : a partir de --drift-inicio (fração do histórico de cada cliente) os valores
           são multiplicados por --fator-valor e parte das transações muda para a
           categoria --categoria-drift (simula mudança de regime)

Uso (API no ar; v3 em :8000 e v2 em :8001, ou use --url):
    python -m utils.gerar_trafego --model v3 --clientes 20
    python -m utils.gerar_trafego --model v3 --clientes 20 --cenario drift
    python -m utils.gerar_trafego --model v2 --clientes 20

Ao final mostra a taxa de fraude REAL do lote e as métricas contra o rótulo do dataset.
Para comparar v2 e v3 nos mesmos clientes, use o mesmo --seed nas duas execuções.

Observações:
  * As requisições são sequenciais de propósito (a API grava o log sem trava).
  * A v3 guarda o estado do cliente em memória: ao repetir o teste, use clientes novos
    (sem --seed o sorteio é diferente a cada execução) ou reinicie a API.
  * Antes de começar, o prediction_log.csv atual é ARQUIVADO (renomeado), para o monitor
    ver só este lote. Use --manter-log para não arquivar.
"""

import os
import sys
import time
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score
)

from src.data.load_data import carregar_dados

DATA_PATH = "data/raw/v2/bs140513_032310_v2.csv"
LOG_PATH = "monitoring/logs/prediction_log.csv"
URLS = {"v2": "http://127.0.0.1:8001/predict", "v3": "http://127.0.0.1:8000/predict"}


def arquivar_log():
    if os.path.exists(LOG_PATH):
        destino = LOG_PATH.replace(".csv", f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        os.rename(LOG_PATH, destino)
        print(f"📦 Log anterior arquivado em {destino}")


def montar_transacoes(df, n_clientes, seed):
    rng = np.random.default_rng(seed)
    clientes = df["customer"].drop_duplicates().to_numpy()
    escolhidos = rng.choice(clientes, size=min(n_clientes, len(clientes)), replace=False)

    sel = df[df["customer"].isin(escolhidos)].copy()
    sel = sel.sort_values("step", kind="stable").reset_index(drop=True)  # ordem de step; a de cada cliente se mantém
    sel["pos"] = sel.groupby("customer").cumcount()
    sel["n_cliente"] = sel.groupby("customer")["step"].transform("size")
    return sel, rng


def aplicar_drift(sel, rng, inicio, fator, categoria, pct_categoria):
    sel = sel.copy()
    mask = sel["pos"] >= sel["n_cliente"] * inicio
    sel["amount"] = pd.to_numeric(sel["amount"], errors="coerce")
    sel.loc[mask, "amount"] = (sel.loc[mask, "amount"] * fator).round(2)
    troca = mask & (rng.random(len(sel)) < pct_categoria)
    sel.loc[troca, "category"] = categoria
    print(f"🌪️  Drift aplicado em {int(mask.sum()):,} transações "
          f"(valores x{fator}; {int(troca.sum()):,} mudaram para {categoria})")
    return sel


def payload(r):
    age = pd.to_numeric(r["age"], errors="coerce")
    return {
        "step": int(r["step"]),
        "amount": float(r["amount"]),
        "customer": str(r["customer"]),
        "merchant": str(r["merchant"]),
        "category": str(r["category"]),
        "zipcodeOri": str(r["zipcodeOri"]),
        "zipMerchant": str(r["zipMerchant"]),
        "gender": str(r["gender"]) if pd.notna(r["gender"]) else "U",
        "age": 0 if pd.isna(age) else int(age),
    }


def main():
    ap = argparse.ArgumentParser(description="Gerador de tráfego para as APIs v2/v3")
    ap.add_argument("--model", choices=["v2", "v3"], default="v3")
    ap.add_argument("--url", default=None, help="URL do /predict (padrão: por versão)")
    ap.add_argument("--clientes", type=int, default=20, help="clientes completos a enviar (≈145 transações cada)")
    ap.add_argument("--cenario", choices=["normal", "drift"], default="normal")
    ap.add_argument("--seed", type=int, default=None, help="semente do sorteio de clientes")
    ap.add_argument("--drift-inicio", type=float, default=0.5, help="fração do histórico a partir da qual o drift começa")
    ap.add_argument("--fator-valor", type=float, default=2.5, help="multiplicador dos valores no drift")
    ap.add_argument("--categoria-drift", default="es_travel")
    ap.add_argument("--pct-categoria", type=float, default=0.2, help="parte das transações em drift que muda de categoria")
    ap.add_argument("--max", type=int, default=None, help="limita o total de transações enviadas")
    ap.add_argument("--manter-log", action="store_true", help="não arquivar o prediction_log.csv atual")
    args = ap.parse_args()

    url = args.url or URLS[args.model]

    # Servidor no ar?
    try:
        requests.get(url.rsplit("/", 1)[0] + "/docs", timeout=5)
    except requests.exceptions.RequestException:
        print(f"❌ Não consegui falar com a API em {url}. Ela está no ar?")
        sys.exit(1)

    df = carregar_dados(DATA_PATH)
    sel, rng = montar_transacoes(df, args.clientes, args.seed)
    if args.cenario == "drift":
        sel = aplicar_drift(sel, rng, args.drift_inicio, args.fator_valor, args.categoria_drift, args.pct_categoria)
    if args.max:
        sel = sel.head(args.max)

    total = len(sel)
    print(f"🚀 {total:,} transações de {sel['customer'].nunique()} clientes | modelo {args.model} | cenário {args.cenario} | {url}")

    if not args.manter_log:
        arquivar_log()

    sessao = requests.Session()
    lat, probas, idx_ok, erros, consecutivos = [], [], [], 0, 0
    inicio = time.time()

    for i, (idx, r) in enumerate(sel.iterrows(), start=1):
        try:
            resp = sessao.post(url, json=payload(r), timeout=60)
            if resp.status_code == 200:
                body = resp.json()
                probas.append(body["fraud_probability"])
                idx_ok.append(idx)
                lat.append(resp.elapsed.total_seconds() * 1000)
                consecutivos = 0
            else:
                erros += 1
                consecutivos += 1
                print(f"⚠️  HTTP {resp.status_code}: {resp.text[:150]}")
        except requests.exceptions.RequestException as e:
            erros += 1
            consecutivos += 1
            print(f"⚠️  Falha na requisição {i}: {type(e).__name__}")

        if consecutivos >= 5:
            print("❌ 5 erros seguidos; interrompendo.")
            break

        if i % 200 == 0 or i == total:
            dec = time.time() - inicio
            restante = dec / i * (total - i)
            print(f"   {i:,}/{total:,} | {dec:.0f}s decorridos | ~{restante:.0f}s restantes")

    if lat:
        probas = np.array(probas)
        print("\n📊 Resumo do envio")
        print(f"   Enviadas com sucesso: {len(lat):,} | erros: {erros}")
        print(f"   Latência (ms): mediana={np.median(lat):.0f} | P95={np.percentile(lat, 95):.0f} | máx={max(lat):.0f}")
        print(f"   Probabilidade média: {probas.mean():.4f} | alertas (≥0.5): {(probas >= 0.5).sum():,} ({(probas >= 0.5).mean():.2%})")
        y = sel.loc[idx_ok, "fraud"].astype(int).to_numpy()
        pred = (probas >= 0.5).astype(int)
        print(f"   Fraudes reais no lote: {int(y.sum()):,} ({y.mean():.2%}) | dataset inteiro: 1.21%")
        if y.sum() > 0 and y.sum() < len(y):
            print(f"   Contra o rótulo (limiar 0.5): ROC-AUC={roc_auc_score(y, probas):.4f} | "
                  f"PR-AUC={average_precision_score(y, probas):.4f} | "
                  f"precision={precision_score(y, pred, zero_division=0):.3f} | "
                  f"recall={recall_score(y, pred, zero_division=0):.3f} | "
                  f"F1={f1_score(y, pred, zero_division=0):.3f}")
        nota = "valores alterados pelo drift, rótulo original: leia com cautela; " if args.cenario == "drift" else ""
        print(f"   ({nota}parte destas linhas foi usada no treino, então as métricas são otimistas; "
              f"servem para comparar versões no mesmo lote)")
        print(f"\n➡️  Agora rode: python -m monitoring.monitor --model {args.model} --window 1")


if __name__ == "__main__":
    main()
