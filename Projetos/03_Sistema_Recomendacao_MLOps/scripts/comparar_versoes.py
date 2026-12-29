"""Compara as respostas das versões v1, v2 e v3 para o mesmo cliente.

Uso:
    # contra o app agregador (padrão)
    python scripts/comparar_versoes.py --cliente 22369 --top-k 5

    # contra os 3 apps individuais em portas diferentes
    python scripts/comparar_versoes.py --modo individual --cliente 22369

    # salvando o resultado em JSON pra relatório
    python scripts/comparar_versoes.py --cliente 22369 --salvar resultado.json
"""
import argparse
import json
import sys
from time import perf_counter

import requests

# ---------------------------------------------------------------- config

BASE_AGREGADOR = "http://127.0.0.1:8000"

PORTA_INDIVIDUAL = {
    "v1": "http://127.0.0.1:8001",
    "v2": "http://127.0.0.1:8002",
    "v3": "http://127.0.0.1:8003",
}

# ---------------------------------------------------------------- helpers


def montar_payload(cliente_id: int, top_k: int, categoria: str | None) -> dict:
    payload = {"cliente_id": cliente_id, "top_k": top_k}
    if categoria:
        payload["categoria"] = categoria
    return payload


def chamar(base_url: str, versao: str, payload: dict) -> dict:
    """Chama /{versao}/recomendar e devolve {ok, status, tempo_ms, data|erro}."""
    url = f"{base_url}/{versao}/recomendar"
    t0 = perf_counter()
    try:
        r = requests.post(url, json=payload, timeout=60)
        dt = (perf_counter() - t0) * 1000
        if r.status_code == 200:
            return {"ok": True, "status": r.status_code, "tempo_ms": round(dt, 1), "data": r.json()}
        return {"ok": False, "status": r.status_code, "tempo_ms": round(dt, 1), "erro": r.text[:300]}
    except requests.RequestException as e:
        dt = (perf_counter() - t0) * 1000
        return {"ok": False, "status": None, "tempo_ms": round(dt, 1), "erro": str(e)}


# ---------------------------------------------------------------- exibição


def resumo_versao(versao: str, resultado: dict) -> dict:
    """Extrai métricas comparáveis de uma resposta."""
    if not resultado["ok"]:
        return {
            "versao": versao,
            "ok": False,
            "tempo_ms": resultado["tempo_ms"],
            "erro": resultado.get("erro"),
        }

    data = resultado["data"]
    recs = data.get("recomendacoes", [])
    categorias = []
    explicacoes = 0
    for r in recs:
        # categoria não vem no schema; inferimos pela presença de explicacao
        if r.get("explicacao"):
            explicacoes += 1

    return {
        "versao": versao,
        "ok": True,
        "modelo_versao": data.get("modelo_versao"),
        "n_itens": len(recs),
        "n_com_explicacao": explicacoes,
        "tempo_ms": resultado["tempo_ms"],
        "itens": recs,
    }


def imprimir_cabecalho(cliente_id: int, top_k: int, categoria: str | None, modo: str):
    print("=" * 72)
    print(f"  Comparativo de versões  |  cliente={cliente_id}  top_k={top_k}  categoria={categoria}")
    print(f"  modo={modo}")
    print("=" * 72)


def imprimir_tabela_resumo(resumos: list[dict]):
    print()
    print(f"{'versão':<6} {'modelo':<28} {'itens':>5} {'c/explic':>9} {'tempo(ms)':>10}")
    print("-" * 72)
    for r in resumos:
        if not r["ok"]:
            print(f"{r['versao']:<6} {'ERRO':<28} {'-':>5} {'-':>9} {r['tempo_ms']:>10}")
            continue
        print(
            f"{r['versao']:<6} {r['modelo_versao']:<28} {r['n_itens']:>5} "
            f"{r['n_com_explicacao']:>9} {r['tempo_ms']:>10}"
        )


def imprimir_detalhe(versao: str, resumo: dict, largura_nome: int = 42):
    print()
    print(f"--- {versao} ---")
    if not resumo["ok"]:
        print(f"  ERRO: {resumo.get('erro')}")
        return
    for i, item in enumerate(resumo["itens"], 1):
        nome = item["produto_nome"]
        if len(nome) > largura_nome:
            nome = nome[: largura_nome - 1] + "…"
        tem_exp = "✔" if item.get("explicacao") else " "
        print(
            f"  {i}. [{item['produto_id']:>5}] {nome:<{largura_nome}} "
            f"score={item['score']:.4f}  exp={tem_exp}"
        )
        if item.get("explicacao"):
            print(f"       ↳ {item['explicacao']}")


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description="Compara v1/v2/v3 do sistema de recomendação.")
    ap.add_argument("--cliente", type=int, required=True, help="cliente_id")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--categoria", type=str, default=None, help="opcional (cold-start)")
    ap.add_argument(
        "--modo",
        choices=["agregador", "individual"],
        default="agregador",
        help="agregador = 1 porta (api.app); individual = 3 portas (api.vN.main_api)",
    )
    ap.add_argument("--salvar", type=str, default=None, help="caminho pra salvar o JSON cru")
    args = ap.parse_args()

    payload = montar_payload(args.cliente, args.top_k, args.categoria)
    bases = (
        {v: BASE_AGREGADOR for v in ("v1", "v2", "v3")}
        if args.modo == "agregador"
        else PORTA_INDIVIDUAL
    )

    imprimir_cabecalho(args.cliente, args.top_k, args.categoria, args.modo)

    brutos = {}
    resumos = []
    for versao, base in bases.items():
        resultado = chamar(base, versao, payload)
        brutos[versao] = resultado
        resumos.append(resumo_versao(versao, resultado))

    imprimir_tabela_resumo(resumos)

    for resumo in resumos:
        imprimir_detalhe(resumo["versao"], resumo)

    if args.salvar:
        with open(args.salvar, "w", encoding="utf-8") as f:
            json.dump({"payload": payload, "respostas": brutos}, f, ensure_ascii=False, indent=2)
        print(f"\n💾 Salvo em {args.salvar}")

    # código de saída: 0 se todas ok, 1 se alguma falhou
    sys.exit(0 if all(r["ok"] for r in resumos) else 1)


if __name__ == "__main__":
    main()
    