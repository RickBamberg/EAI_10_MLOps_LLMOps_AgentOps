"""
Features para a API v2 (stateless: uma transação por vez, sem histórico do cliente).

Calcula as mesmas 12 features do modelo v2, mas sem estado. As features que dependem
do histórico viram aproximações fixas (listadas abaixo). Essa é a limitação conhecida
da v2: o modelo foi treinado com features que dependem do histórico do cliente
(src/features/v2/build_features.py) e é servido com estas aproximações, o que gera um
desalinhamento entre treino e API. A v3 corrige isso mantendo o estado do cliente.

Para medir o efeito: python -m utils.experimento_desalinhamento_v2

Aproximações (sem histórico):
  qtd_transacoes = 1, alert_freq = 0, primeira_tx_merchant = 1, num_zipcodes_cliente = 1,
  amount_media_5steps = amount,
  alert_valor e valor_relativo_cliente calculados contra a média/desvio da população.
"""

import pandas as pd

from monitoring.features_config import FEATURES_ESTAVEIS

# Estatísticas globais do dataset (usadas no lugar do histórico do cliente)
POPULATION_STATS = {
    'amount_mean_global': 37.96,
    'amount_std_global': 112.54,
    'fraud_rate_global': 0.0121
}

# Valores usados quando um campo opcional não vem na requisição (ou vem None)
DEFAULTS = {"age": 0, "gender": "U", "zipcodeOri": "0", "zipMerchant": "0"}


def codificar(serie, encoder):
    """Usa o encoder do treino (encoders_v2.pkl); valor desconhecido vira -1."""
    mapa = {classe: i for i, classe in enumerate(encoder.classes_)}
    return serie.map(mapa).fillna(-1).astype(int)


def build_features_api_df(df, encoders):
    """
    Versão vetorizada: recebe um DataFrame de transações e devolve o DataFrame
    com as 12 features, na ordem de FEATURES_ESTAVEIS. Mesmo código para 1 ou N linhas.
    """
    df = df.copy()

    # Campos opcionais ausentes ou None
    for col, default in DEFAULTS.items():
        if col in df.columns:
            df[col] = df[col].fillna(default)
        else:
            df[col] = default

    # Limpeza de texto (formato do BankSim)
    for col in ("gender", "category", "zipcodeOri", "zipMerchant"):
        df[col] = df[col].astype(str).str.strip().str.replace("'", "", regex=False)

    amount = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
    mean_g = POPULATION_STATS['amount_mean_global']
    std_g = POPULATION_STATS['amount_std_global']

    out = pd.DataFrame(index=df.index)
    out["amount"] = amount
    out["age"] = pd.to_numeric(df["age"], errors="coerce").fillna(0)
    out["gender_encoded"] = codificar(df["gender"], encoders["gender"])
    out["category_encoded"] = codificar(df["category"], encoders["category"])

    # Sem histórico do cliente: aproximações fixas
    out["qtd_transacoes"] = 1
    out["alert_freq"] = 0
    out["alert_valor"] = (amount > mean_g + 3 * std_g).astype(int)
    out["valor_relativo_cliente"] = amount / (mean_g + 1e-6)
    out["amount_media_5steps"] = amount
    out["primeira_tx_merchant"] = 1
    out["mesma_localizacao"] = (df["zipcodeOri"] == df["zipMerchant"]).astype(int)
    out["num_zipcodes_cliente"] = 1

    return out[FEATURES_ESTAVEIS].apply(pd.to_numeric, errors="coerce").fillna(0)


def build_features_api(transaction_dict, encoders):
    """Features de 1 transação isolada (DataFrame de 1 linha, 12 colunas)."""
    return build_features_api_df(pd.DataFrame([transaction_dict]), encoders)


def build_features_api_batch(transactions_list, encoders):
    """Features de várias transações (lista de dicts)."""
    return build_features_api_df(pd.DataFrame(transactions_list), encoders)


def validate_transaction(transaction_dict):
    """
    Valida se a transação tem os campos mínimos necessários
    Returns: (is_valid, error_message)
    """
    required_fields = ['customer', 'merchant', 'amount', 'category']

    missing = [f for f in required_fields if f not in transaction_dict]
    if missing:
        return False, f"Campos obrigatórios faltando: {missing}"

    if transaction_dict.get('amount', 0) <= 0:
        return False, "Amount deve ser maior que 0"

    return True, None


if __name__ == "__main__":
    # Teste rápido: python -m src.features.v2.build_features_api
    import joblib

    encoders = joblib.load("artifacts/model_v2/encoders_v2.pkl")
    transaction = {
        'step': 10, 'customer': 'C123', 'merchant': 'M456', 'category': 'es_food',
        'amount': 950.0, 'age': 3, 'gender': 'F', 'zipcodeOri': '28007', 'zipMerchant': '28007'
    }

    is_valid, error = validate_transaction(transaction)
    if not is_valid:
        print(f"❌ Transação inválida: {error}")
    else:
        X = build_features_api(transaction, encoders)
        print("✅ Features construídas:")
        print(X.T)
