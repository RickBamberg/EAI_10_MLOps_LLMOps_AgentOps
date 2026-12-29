# src/llm/deepseek_client.py
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# Procura o .env no diretório correto
def find_env_file():
    current_dir = Path(__file__).resolve()
    possible_paths = [
        current_dir.parent.parent.parent / ".env",           # raiz do projeto
        current_dir.parent.parent.parent.parent / ".env",    # raiz do EAI_10
    ]
    for env_path in possible_paths:
        if env_path.exists():
            print(f"✅ Carregando .env de: {env_path}")
            load_dotenv(dotenv_path=env_path, override=True)
            return True
    print("⚠️ Arquivo .env não encontrado")
    return False

find_env_file()

# Pega a chave da API
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if DEEPSEEK_API_KEY:
    DEEPSEEK_API_KEY = DEEPSEEK_API_KEY.strip('"')

if not DEEPSEEK_API_KEY:
    raise ValueError(
        "DEEPSEEK_API_KEY não encontrada no .env.\n"
        "Crie um arquivo .env na raiz do projeto (02_Deteccao_Fraudes_MLOps/.env)\n"
        "ou na raiz do EAI_10 com: DEEPSEEK_API_KEY=sua_chave_aqui"
        )

DEEPSEEK_BASE_URL = "https://api.deepseek.com"

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL
)

MODEL_NAME = "deepseek-chat"

# Mediana do valor (amount) na amostra de referência do treino (reference_features_v3.csv)
MEDIANA_VALOR_TREINO = 27.0
# BankSim: step é o dia da simulação (0 a 179), não a hora do dia
STEP_MAX = 179
# Cold start: na primeira transação do cliente valor_relativo_cliente vira ~1e6 a 1e9
LIMITE_COLD_START = 1e5

SYSTEM_PROMPT = """Você é um analista sênior de fraudes. Use SOMENTE os dados fornecidos.
Não invente informações que não estão nos dados: não há dispositivo, IP, horário do dia nem localização.
Não presuma padrões de ataque (como teste de cartão) sem evidência nos sinais; se os dados forem
insuficientes para uma hipótese, diga isso.
Responda em português, em no máximo 4 linhas, neste formato:
**Por que o modelo suspeitou:** (ancore nos valores e sinais fornecidos)
**Ação sugerida:** (uma ação concreta)"""


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt(v):
    n = _num(v)
    if n is None:
        return "n/d"
    return str(int(n)) if n.is_integer() else f"{n:.2f}"


def formatar_sinais(sinais):
    """Sinais do modelo em linguagem clara, conforme monitoring/online_features.py
    (todos calculados com o estado do cliente ANTES da transação atual)."""
    if not sinais:
        return "SINAIS DO MODELO: indisponíveis (use apenas os dados da transação)."
    rel = _num(sinais.get("valor_relativo_cliente"))
    # Sem histórico a média é 0 e valor_relativo_cliente vira amount/1e-6 (~1e6 a 1e9)
    primeira = rel is not None and rel > LIMITE_COLD_START
    linhas = ["SINAIS DO MODELO (calculados com o histórico do cliente antes desta transação):"]
    if primeira:
        linhas.append("- Primeira transação do cliente na base: sem histórico para comparar")
    elif rel is not None:
        linhas.append(f"- Valor relativo à média histórica do cliente: {rel:.2f}x")
    media = _num(sinais.get("amount_media_5steps"))
    if media is not None and not primeira:
        linhas.append(f"- Média das últimas 5 transações do cliente: R$ {media:.2f}")
    alerta_valor = _num(sinais.get("alert_valor"))
    if alerta_valor is not None and not primeira:  # na primeira transação alert_valor=1 é artefato
        linhas.append("- Valor acima de média + 3 desvios do histórico do cliente: "
                      + ("sim" if alerta_valor >= 1 else "não"))
    merchant = _num(sinais.get("primeira_tx_merchant"))
    if merchant is not None:
        linhas.append(f"- Primeira compra do cliente neste merchant: {'sim' if merchant >= 1 else 'não'}")
    qtd = _num(sinais.get("qtd_transacoes"))
    if qtd is not None:
        linhas.append(f"- Transações do cliente no mesmo dia (step) antes desta: {int(qtd)}")
    alerta_freq = _num(sinais.get("alert_freq"))
    if alerta_freq is not None:
        linhas.append("- Mais de 3 transações no mesmo dia antes desta: "
                      + ("sim" if alerta_freq >= 1 else "não"))
    return "\n".join(linhas)


def get_deepseek_insight(transaction, fraud_probability, customer_history=None):
    """Gera insight sobre transação suspeita usando DeepSeek Chat.

    customer_history: dict com as features que o modelo usou nessa predição (o worker lê do
    log de predições pelo request_id), ou None.
    """
    amount = transaction.get("amount") or 0
    razao = amount / MEDIANA_VALOR_TREINO if MEDIANA_VALOR_TREINO else 0

    prompt = f"""TRANSAÇÃO SINALIZADA (probabilidade de fraude: {fraud_probability*100:.1f}%)
- Cliente: {transaction.get('customer')}
- Merchant: {transaction.get('merchant', 'N/A')}
- Categoria: {transaction.get('category', 'N/A')}
- Valor: R$ {amount:.2f} ({razao:.1f}x a mediana de R$ {MEDIANA_VALOR_TREINO:.0f} de todas as transações do treino; não é a mediana deste cliente)
- Dia da simulação (step): {transaction.get('step', 0)} (escala de 0 a {STEP_MAX}; não é hora do dia)

{formatar_sinais(customer_history)}"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=350,
            temperature=0.2,
        )

        insight = response.choices[0].message.content.strip()
        return {
            "success": True,
            "insight": insight,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        }

    except Exception as e:
        return {
            "success": False,
            "insight": f"Erro na análise: {str(e)}",
            "error": str(e)
        }
