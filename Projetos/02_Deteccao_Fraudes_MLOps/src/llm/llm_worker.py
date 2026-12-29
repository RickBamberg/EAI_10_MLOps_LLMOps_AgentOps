# python src/llm/llm_worker.py
import sys
import os
from pathlib import Path

# Adiciona o diretório raiz ao Python path
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

import json
import time
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

# Configuração do .env
def setup_env():
    env_paths = [
        ROOT_DIR / ".env",
        ROOT_DIR.parent / ".env",   # raiz do EAI_10
    ]
    for env_path in env_paths:
        if env_path.exists():
            print(f"✅ Carregando .env de: {env_path}")
            load_dotenv(dotenv_path=env_path, override=True)
            return True
    print("⚠️ Nenhum arquivo .env encontrado!")
    return False

# Setup inicial
setup_env()

# Verifica a chave
api_key = os.getenv("DEEPSEEK_API_KEY")
if api_key:
    # Remove aspas se houver
    api_key = api_key.strip('"')
    os.environ["DEEPSEEK_API_KEY"] = api_key
    print("✅ DEEPSEEK_API_KEY carregada")
else:
    print("❌ DEEPSEEK_API_KEY não encontrada!")
    print("\nSoluções:")
    print("1. Crie um .env na raiz do projeto: 02_Deteccao_Fraudes_MLOps/.env")
    print("2. Ou na raiz do EAI_10: EAI_10_MLOps_LLMOps_AgentOps/.env")
    print("3. Conteúdo: DEEPSEEK_API_KEY=sua_chave")
    sys.exit(1)

# Importa o cliente DeepSeek
from src.llm.deepseek_client import get_deepseek_insight

# Configuração de paths
BASE_DIR = ROOT_DIR
QUEUE_PATH = BASE_DIR / "monitoring/logs/llm_queue.json"
INSIGHTS_PATH = BASE_DIR / "monitoring/logs/llm_insights.json"
PROCESSED_IDS_PATH = BASE_DIR / "monitoring/logs/processed_llm_ids.txt"
PREDICTION_LOG_PATH = BASE_DIR / "monitoring/logs/prediction_log.csv"

# Features do modelo repassadas ao LLM (lidas do log de predições pelo request_id)
FEATURES_CONTEXTO = [
    "valor_relativo_cliente", "amount_media_5steps", "qtd_transacoes",
    "primeira_tx_merchant", "num_zipcodes_cliente", "alert_freq", "alert_valor",
]


def carregar_features_do_log(request_ids):
    """request_id -> {feature: valor} a partir do prediction_log.csv atual.
    O gerar_trafego arquiva o log a cada lote: itens de lotes antigos ficam sem features."""
    if not PREDICTION_LOG_PATH.exists() or not request_ids:
        return {}
    try:
        df = pd.read_csv(PREDICTION_LOG_PATH, low_memory=False,
                         usecols=lambda c: c == "request_id" or c in FEATURES_CONTEXTO)
    except (OSError, ValueError, pd.errors.ParserError):
        return {}
    df = df[df["request_id"].isin(request_ids)]
    colunas = [c for c in FEATURES_CONTEXTO if c in df.columns]
    return {
        str(linha["request_id"]): {c: (None if pd.isna(linha[c]) else float(linha[c])) for c in colunas}
        for linha in df.to_dict("records")
    }

def load_processed_ids():
    """Carrega IDs já processados para evitar duplicação"""
    if PROCESSED_IDS_PATH.exists():
        with open(PROCESSED_IDS_PATH, "r") as f:
            return set(line.strip() for line in f)
    return set()

def save_processed_id(request_id):
    """Salva ID processado"""
    PROCESSED_IDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_IDS_PATH, "a") as f:
        f.write(f"{request_id}\n")

def process_llm_queue():
    """Worker que processa fila com DeepSeek"""
    print("\n" + "="*60)
    print("🤖 DeepSeek LLM Worker iniciado")
    print("="*60)
    print(f"📁 Monitorando fila: {QUEUE_PATH}")
    print(f"💾 Insights salvos em: {INSIGHTS_PATH}")
    print("="*60 + "\n")
    
    processed_ids = load_processed_ids()
    
    while True:
        try:
            if not QUEUE_PATH.exists():
                time.sleep(3)
                continue
            
            with open(QUEUE_PATH, "r", encoding='utf-8') as f:
                queue = json.load(f)
            
            # Filtra não processados
            pending = [item for item in queue if item["request_id"] not in processed_ids]
            
            if pending:
                print(f"\n📊 Processando {len(pending)} nova(s) transação(ões)...")
                features_por_id = carregar_features_do_log({item["request_id"] for item in pending})
                
                for item in pending:
                    print(f"\n🔄 Analisando transação {item['request_id'][:8]}...")
                    print(f"   Probabilidade: {item['fraud_probability']*100:.1f}%")
                    print(f"   Valor: R$ {item['transaction'].get('amount', 0):.2f}")
                    print(f"   Merchant: {item['transaction'].get('merchant', 'N/A')}")
                    
                    # Chama DeepSeek (com as features do modelo, quando o log ainda tem o request_id)
                    features = features_por_id.get(item["request_id"])
                    result = get_deepseek_insight(
                        transaction=item["transaction"],
                        fraud_probability=item["fraud_probability"],
                        customer_history=features
                    )
                    
                    # Prepara registro do insight
                    insight_record = {
                        "request_id": item["request_id"],
                        "generated_at": datetime.now().isoformat(),
                        "fraud_probability": item["fraud_probability"],
                        "insight": result["insight"],
                        "transaction": item["transaction"],
                        "model_features": features,
                        "llm_used": "deepseek-chat",
                        "success": result["success"],
                        "tokens_used": result.get("usage", {}).get("total_tokens", 0) if result["success"] else 0
                    }
                    
                    # Salva insight
                    if INSIGHTS_PATH.exists():
                        with open(INSIGHTS_PATH, "r", encoding='utf-8') as f:
                            insights = json.load(f)
                    else:
                        insights = []
                    
                    insights.append(insight_record)
                    
                    with open(INSIGHTS_PATH, "w", encoding='utf-8') as f:
                        json.dump(insights, f, indent=2, ensure_ascii=False)
                    
                    # Marca como processado
                    processed_ids.add(item["request_id"])
                    save_processed_id(item["request_id"])
                    
                    # Log do resultado
                    if result["success"]:
                        cost = result["usage"]["total_tokens"] * 0.00014 / 1000
                        print(f"   ✅ Insight gerado!")
                        print(f"   💡 {result['insight']}")
                        print(f"   📊 Tokens: {result['usage']['total_tokens']} | Custo: ${cost:.6f}")
                    else:
                        print(f"   ❌ Falha: {result.get('error', 'Erro desconhecido')}")
                    
                    time.sleep(0.5)
            
            time.sleep(3)
            
        except Exception as e:
            print(f"❌ Erro no worker: {str(e)}")
            time.sleep(10)

if __name__ == "__main__":
    process_llm_queue()
    