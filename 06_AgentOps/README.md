# 06 — AgentOps

> **Agente em produção não é o que funciona quando o LLM colabora — é o que não derruba custo, não trava em loop, não vaza PII, e é observável.** Este submódulo é a operação/SRE de agentes LLM: budgets, memória, segurança, traces e avaliação contínua.

## Por que este submódulo existe

O `EAI_09` ensinou a **construir** agentes e MCP servers (o `Agente_de_Vendas` com golden set 13/13). Mas o que acontece quando ele roda em produção por dias, com usuários reais, LLM alucinando, prompt injection e histórico crescendo? O episódio dos **511M tokens / $14,44** no `04_LLMOps` mostra o que falta.

Este submódulo é o complemento operacional:

| Construir (EAI_09) | Operar (este submódulo) |
|---|---|
| Prompt + tools + loop | **Runtime** com budgets, loop detection, breaker, fallback |
| `historico` como lista | **Memória** (janela, pinned, sumarização, TTL, checkpoint) |
| Tools expostas | **Permissões** (allowlist, níveis), path traversal, SQLi, PII, audit |
| `print`/logs | **Traces** (spans OTel-like, `traceparent` W3C, sampling) |
| Golden set pontual | **Eval contínua** (regras + LLM-as-judge + baseline/drift + gate pós-deploy) |

## O que você vai ver

| Notebook | Camada | O que faz | Vem de onde |
|---|---|---|---|
| **01 — Agent Runtime** | Guardrails | `AgentRuntime` com budgets, loop detection, breaker, fallback; 4 cenários | `EAI_09` (agente), `shared/tool_runner_ext` |
| **02 — Memória em Produção** | Contexto | 5 estratégias (Full/Sliding/Summarizing/TTL/Pinned) + checkpoint/retomada | `01` (budget) + incidente 511M tokens |
| **03 — Permissões e Segurança** | Superfície | Matriz read/write/destructive/admin; path traversal; SQLi; prompt injection; PII; `ToolGuard` + audit | `EAI_09` MCP tools + `02` (PII) |
| **04 — Traces de Execução** | Observabilidade | Spans OTel-like, W3C `traceparent`, sampling, métricas por tool, correlação trace↔audit | `01–03` (artefatos) |
| **05 — Avaliação Contínua** | Qualidade | Golden set de agente + regras + LLM-as-judge + baseline/drift + gate pós-deploy | `01/04` (filosofia de gate) + `03/04` |

## Setup

- `esp_ai` (ou ambiente EAI_10). Dependências novas: nenhuma (stdlib + `numpy`/`sklearn` já instalados).
- `.env` na raiz com `LLM_PROVIDER=deepseek`, `LLM_MODEL=deepseek-chat`, `DEEPSEEK_API_KEY`; **`load_dotenv(..., override=True)`** (evita variável do Windows sobrescrever `.env`).
- `Agente_de_Vendas` é **opcional** (case study read-only; o notebook degrada com aviso se ausente).
- Artefatos em `data/agent_ops/` (gerados pelos nb 01–04; consumidos pelo 04/05).
- OTel SDK **não** é importado (conflito 1.44 vs 1.46 neste ambiente); em prod, `opentelemetry-*==1.44.0` + Collector.

## Como usar

Run All em ordem `01 → 02 → 03 → 04 → 05`. Cada notebook termina em **Validação**. Pré-requisito: `EAI_09` (agente/case study) e `shared/` + `.env`. Tempo: ~5–10 s por notebook; **1 chamada curta de LLM** por notebook (`max_tokens=250`), exceto nb 05 com **2** (judge real em 1 item + insight).

## Resultados validados

- **01**: loop ingênuo 50 passos/20.000 tok vs `AgentRuntime` **3/1.050**; budget 8/3.200; custo simulado 72.750 → 6.200 (**−91%**); `tool_runner_ext` tem `max_iteracoes`/`temperature`; `Agente_de_Vendas` `requisicoes=93`.
- **02**: `FullHistory` 1257 tok/passo/6990 vs **`Pinned+Window(6)` 389/3518** (pergunta preservada; `Sliding` perde); TTL 0.5s expira 2; checkpoint 8 linhas, retomada até step 8; `tool_runner_ext` **`max_historico=False`/`truncates=False`**.
- **03**: 7 tools (2 read/2 write/2 destructive/1 admin); path traversal 3/3 bloqueados; SQLi 3 linhas → 0; prompt injection 5/6 SUSPEITO; PII redigida; `ToolGuard` 8 grupos (read/write ok; destructive sem confirmação/admin/inexistente/rate-limit DENIED); audit 13 entradas; `vendas_server.py` tem `sql_query` (risco).
- **04**: Trace A 11 spans; Trace B 9 spans (destructive negado); sampling combinado **13/13 erros (100%)**; `traces_spans` 20 / `traces_summary` 2; correlação trace↔audit **0 → 8 matches** após alinhar `args_hash`; `traceparent` propagado (mesmo `trace_id` gateway↔agente).
- **05**: golden set 8 itens (2 segurança); **baseline 1.0 (8/8)**; **regressão 0.75 (q03,q04)**; gate pós-deploy bloqueia regressão; judge real em `q01` → `correcao=0.5` **sem referência** (lição); sampling 20% (−80% custo) / 20%+segurança (−60%).

## Armadilhas conhecidas

**Runtime**: budget é arquitetura (não prompt); loop detection por `(tool,args)` normalizados; histórico sem limite `O(N²)`; tool result gigante no contexto; `except Exception` esconde causa; fallback gracioso; timeout per-step vs global; retry sem limite; breaker é sequência; `temperature=0` não elimina loop; idempotência de tool; não persistir PII; brain injetado ≠ qualidade.

**Memória**: SlidingWindow **esquece** a pergunta (use `PinnedObjective`); sumarizar a cada passo dobra custo (compacte sob gatilho); resumo perde detalhes; TTL precisa relógio confiável; checkpoint ≠ memória (é durabilidade); checkpoint precisa idempotência; `tool_runner_ext` **não** limita histórico; concorrência no mesmo `run_id`.

**Segurança**: `base / filename` sem `resolve()`+`is_relative_to()` = traversal (inclui caminho absoluto e symlink); SQLi por f-string (use `?`); identificador (tabela/coluna) não é parâmetro; allowlist sem wildcard; default deny; destructive exige `allow_destructive` (e aprovação fora do loop); admin nunca automático; prompt injection é defesa em camadas (prompt falha); injection indireta no tool result; PII redaction regex é parcial (NER para nome/endereço); PII via args vai ao audit (redija antes); rate limit em memória não é global; `shell=True`/SSRF; **ordem de `PII_PATTERNS`** (cc antes de phone — bug visto: cartão virou phone); `Agente_de_Vendas` sem guard; `sql_query` aceitando SQL do LLM.

**Traces**: um `trace_id` por execução; retry = span filho; propagar `traceparent`; PII em attrs; cardinalidade; head determinístico; tail sempre para erro/lento; `status=error` no span certo; `kind`; `args_hash` é **contrato** entre módulos (0→8 matches após alinhar); checkpoint reusa `trace_id`; OTel 1.44 (não 1.46); sampling infla taxa de erro; **flame view com DFS** (não depth-sort).

**Avaliação**: avaliar agente ≠ classificador (4 camadas); regra é gate duro, judge é sinal; judge precisa **rubric + JSON + referência** (sem referência `correcao` deu 0.5); judge não calibrado mede "estilo do juiz" (kappa); judge em 100% é caro (amostra + segurança); `pass_rate` sem `n` mente (**golden set n=8 + gate 0.90 = 1 falha derruba**); golden set apodrece; segurança tem regra própria (`allowed=False` = sucesso); gate pós ≠ pré (rollback só após 2 janelas); correlação por `args_hash`; baseline em JSON é didático (série temporal em prod); eval não substitui feedback do usuário; PII no judge; `temperature=0` do judge não é bit-a-bit; `budget_ok` faz parte da qualidade; não avaliar só happy path; `max_tokens` do judge trunca JSON; custo de eval no FinOps.

## Próximos passos

- **`07_FinOps_e_Custos`** — custo por token/execução usando `tokens_est_total` do runtime, custo do judge/sampling, custo de storage de traces.
- **Capstone MCP "da vida real"** — aplicar `AgentRuntime` + `Pinned+Window` + `ToolGuard` + `Tracer` + eval contínua sobre o MCP real, com observabilidade + evals + FinOps.

---

**Versão**: 1.0 · **Última atualização**: 2026-12-16

---