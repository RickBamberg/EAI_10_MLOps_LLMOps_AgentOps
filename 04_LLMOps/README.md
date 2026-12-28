# 04 — LLMOps

> **Prompt é código de produção.** Este submódulo ensina a versionar prompts, cachear respostas com segurança, rotear entre prompts/modelos, decidir A/B com estatística e deployar uma aplicação LLM que trata `incerto` como saída válida.

## Por que este submódulo existe

O MLOps clássico (`01–03`) cobre modelo binário (`predict_proba`). Com LLM, o comportamento está no **prompt** — que muda toda hora, é fácil de editar e invisível em teste. Sem versionamento, cache seguro, roteamento, A/B estatístico e deploy que aceite abstenção, você faz “vibe coding em produção”.

## O que você vai ver

| Notebook | Camada | O que faz |
|---|---|---|
| **01 — Versionamento de prompts** | Prompt como código | `PromptRegistry` v1/v2/v3, hash, changelog, A/B inicial, rollback 1 linha |
| **02 — Cache semântico** | Economia | Cache exato vs TF-IDF; sweep de threshold; falso hit em negação; invalidação por `prompt_hash` |
| **03 — Roteamento** | Custo/qualidade | Barato vs caro por complexidade/confiança; cache+routing multiplicativo (84,4% economia) |
| **04 — A/B testing LLM** | Estatística | Sample size McNemar, bootstrap CI, múltiplas comparações, `acc_validos`/abstenção |
| **05 — Deploy LLM App** | Produção | FastAPI com `/classify`, cache, prompt switch, review queue (`incerto`), `/metrics` |

## Setup

- `esp_ai` (ou ambiente dedicado EAI_10). Dependências novas: nenhuma (usa `fastapi`, `prometheus_client`, `scipy`, `sklearn` já instalados).
- `.env` na raiz com `LLM_PROVIDER=deepseek`, `LLM_MODEL=deepseek-chat`, `DEEPSEEK_API_KEY`.
- **Atenção**: se existir `DEEPSEEK_API_KEY` nas variáveis de ambiente do Windows, ela sobrescreve o `.env` (401). Remova a variável do SO ou use `load_dotenv(..., override=True)` / reinicie o kernel após editar `.env`.
- Evite loops de chamadas rápidas (rate limit). Use sleeps/backoff; em classificação use `max_tokens` baixo.

## Como usar

Run All em ordem `01 → 05`. Cada notebook termina em **Validação**. Pré-requisitos: `01_Fundamentos_MLOps/02` (`reviews_v1.csv`), `01_Fundamentos_MLOps/03` (`mlflow.db`) e `02_ML_Production/01` (padrão FastAPI). Tempo: ~3–5 min (o nb 04 faz 60 chamadas com sleep).

## Resultados validados

- **01**: v1/v2/v3 com hashes `2ff23ec04bcd` / `a1887979d643` / `6069eca78e4a`; acc 100% / 98,33% / 100%; 1 `incerto` no v2.
- **02**: hit rate 98,33% (0,65) → 35% (0,92); falso hit em negação (`não é excelente qualidade` sim 0,934) — TF-IDF não é semântico.
- **03**: `sempre_barato` 45 tokens, `roteado` 47,4 (2,9% caros), `sempre_caro` 125; cache+routing = **15,6%** do custo (economia 84,4%).
- **04**: n=30 (22 easy + 8 adv); v1 100% vs v3 86,67%; n01=0, n10=4; McNemar p=0,125; CI [-26,67%, -3,33%]; **v3 acc_validos 100%, abstenção 13,33%** (os 4 “erros” eram `incerto`).
- **05**: routing por `confianca_v1 < 0,7`; ambíguo → `incerto` (v3); `allow=false` → binário (v1); `/prompt/switch` v3→v1→v3; `/review/queue` 4; chamadas reais v3 → `incerto` e `positivo`.

## Armadilhas conhecidas

- **A/B com output spaces diferentes** (binário vs `incerto`) invalida accuracy bruta; reportar `acc_validos` + `taxa_abstencao`.
- **Falso hit de cache** escondido por augmentação que preserva label; testar com cache de positivos × queries negativas.
- **TF-IDF char n-gram** falha em negação; produção exige embeddings semânticos.
- **Cache key** precisa de `prompt_hash` (+ `allow_abstention`/`model_version`).
- **Roteamento** por score médio/threshold alto nunca dispara; usar `confianca_v1` e calibrar.
- **`except Exception: "ERROR"`** esconde `AuthenticationError`/`429`; logar tipo/status.
- **Rate limit** em loop; usar sleep/backoff.
- **Env do Windows sobrescreve `.env`** → `AuthenticationError` com chave válida; `override=True` ou remover var do SO.
- **Sample aleatório** não cobre adversariais; estratificar.
- **McNemar vs bootstrap** discordam com n pequeno/paráfrases; reportar `n_discordant`.
- **Gasto explosivo** (3.186 req / 511M tokens / $14,44 num dia): loop com histórico/tool results grandes; truncar histórico no agente e monitorar uso.
- **`prompt_switch` sem auth/audit** e **review queue em memória/sem dedup** não servem em produção.

## Próximos passos

`05_RAG_Production` (ingestão contínua, retrieval monitorado), `06_AgentOps` (runtime/traces/evals), `07_FinOps_e_Custos` (ROI de cache/routing e custo por token).

---

**Versão**: 1.0 · **Última atualização**: 2026-12-14

---