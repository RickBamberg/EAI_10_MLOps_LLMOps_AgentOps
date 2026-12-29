"""Cliente DeepSeek — wrapper fino sobre shared.llm_factory.chat().

Mantém a interface pública do cliente original
(DeepSeekClient().explicar_recomendacao(ctx, prod) -> str), para que
explainer.py / api/v3 / dashboard/app.py não precisem mudar.

Configuração do LLM vive no .env (EAI_10 ou 03):
    LLM_PROVIDER=deepseek
    LLM_MODEL=deepseek-chat
    DEEPSEEK_API_KEY=sk-...
"""
import sys
import os
from pathlib import Path

# 1. Bootstrap: encontra shared/ subindo a árvore (padrão EAI_10)
_p = Path(__file__).resolve().parent
while _p != _p.parent and not (_p / "shared").is_dir():
    _p = _p.parent
if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

# 2. Carrega .env (projeto 03 primeiro, depois raiz do EAI_10) — override=True
from dotenv import load_dotenv
for _env in (Path(__file__).resolve().parents[1] / ".env", _p / ".env"):
    if _env.exists():
        load_dotenv(_env, override=True)
        break

# 3. Importa o factory compartilhado (já com env vars carregadas)
from shared.llm_factory import chat, get_provider_info


SYSTEM_PROMPT = (
    "Você explica recomendações de produtos em 1-2 frases curtas, em português, "
    "para um vendedor."
)


class DeepSeekClient:
    """Wrapper compatível com shared.llm_factory.chat().

    O nome 'DeepSeekClient' é mantido por compatibilidade com os callers
    existentes (explainer.py, api/v3/main*.py, dashboard/app.py). O provider
    e o modelo ativos vêm do .env (LLM_PROVIDER, LLM_MODEL, DEEPSEEK_API_KEY).
    """

    def explicar_recomendacao(self, cliente_contexto: dict, produto_recomendado: dict) -> str:
        prompt = self._montar_prompt(cliente_contexto, produto_recomendado)
        return chat(
            prompt=prompt,
            system=SYSTEM_PROMPT,
            temperature=0.3,
            max_tokens=100,
        )

    @staticmethod
    def _montar_prompt(cliente_contexto: dict, produto_recomendado: dict) -> str:
        historico = ", ".join(cliente_contexto.get("produtos_comprados_nomes", [])) or "nenhum histórico"
        return (
            f"Cliente já comprou: {historico}. "
            f"Produto recomendado: {produto_recomendado.get('produto_nome')}. "
            f"Explique brevemente por que essa recomendação faz sentido."
        )
