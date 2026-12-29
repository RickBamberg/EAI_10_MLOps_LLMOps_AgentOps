import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
# ── Path resolution: sobe até encontrar o EAI_07 com shared/ ─────────────
_HERE = Path(__file__).resolve().parent

# Sobe a árvore a partir de __file__ até encontrar shared/llm_factory.py
_root = _HERE
while _root != _root.parent and not (_root / "shared" / "llm_factory.py").exists():
    _root = _root.parent

if not (_root / "shared" / "llm_factory.py").exists():
    raise RuntimeError(f"shared/llm_factory.py não encontrado a partir de {_HERE}")

sys.path.insert(0, str(_root))
print(f'[assistente v2] shared/ encontrado em: {_root}')


from shared.tool_runner import ToolRunner
import shared.bootstrap as bs

load_dotenv(bs.get_project_root() / '.env')

print(f"LLM_MODEL no env: {os.getenv('LLM_MODEL')}")

client = OpenAI(
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url='https://api.deepseek.com'
)

resp = client.chat.completions.create(
    model=os.getenv('LLM_MODEL', 'deepseek-chat'),
    messages=[{'role': 'user', 'content': 'Responda apenas: OK'}],
    temperature=0.0,
    max_tokens=20,
)
print(f"Resposta: {resp.choices[0].message.content!r}")
print(f"Finish reason: {resp.choices[0].finish_reason}")
