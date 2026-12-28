# 07 — FinOps e Custos

> **Custo por token não decide nada.** O KPI é `custo_total / (N × pass_rate)` — quanto custa cada resultado útil. `R$ 0,003/exec` em 100k/dia = R$ 8.828/mês; **sem budget (30 passos) = R$ 61.166/mês** — a conta do incidente dos 511M tokens.

## Por que este submódulo existe

Você fechou `06_AgentOps` (runtime, memória, segurança, traces, eval) e sabe que um loop sem budget custa caro. Aqui você transforma "quanto gastei" em **gestão financeira de IA**: custo por execução, **custo por útil**, otimização (alavancas/ROI), orçamento por time, forecast, showback/chargeback, anomalia e governança.

| Módulo | Pergunta |
|---|---|
| `04_LLMOps` | "Por que gastou 511M tokens?" |
| `06_AgentOps` | "Como evitar que aconteça de novo?" |
| **`07_FinOps` (este)** | **"Quanto custa — e como gerir o orçamento?"** |

## O que você vai ver

| Notebook | Camada | O que faz | Vem de onde |
|---|---|---|---|
| **01 — Custos de inferência** | Unidade | Anatomia (in×out), preços por provider, tokens≠palavras, cache de prefixo, extrapolação, unit economics | `06` artefatos + `04` incidente |
| **02 — Custo por útil** | KPI | `custo/útil = custo/(N×pass_rate)`, retry/abstenção/erro, Pareto qualidade×custo | `06/05` eval + `07/01` preços |
| **03 — Otimização** | Ação | 6 alavancas, impacto×esforço, combinação multiplicativa, ROI, plano de medição | `07/01–02` + `04` cache/roteamento + `06` budget |
| **04 — FinOps para IA** | Governança | Orçamento por time, forecast, showback/chargeback, anomalia, guardrails, fechamento do EAI_10 | `07/01–03` + `06` + `03` dashboards |

## Setup

- `esp_ai` (ou ambiente EAI_10). Dependências novas: nenhuma (`tiktoken` opcional; fallback `len//4`).
- `.env` com `LLM_PROVIDER=deepseek`, `LLM_MODEL=deepseek-chat`, `DEEPSEEK_API_KEY`; `load_dotenv(..., override=True)`.
- Artefatos de `06_AgentOps` em `data/agent_ops/` (opcional; degrada com aviso).
- `Agente_de_Vendas` (opcional, read-only) — `logs/requisicoes.db` **sem coluna de tokens** → `estimativa` explícita.
- Preços em USD/1M tokens (referência) + `USD_BRL` ilustrativo (registre data/câmbio no orçamento).

## Como usar

Run All em ordem `01 → 02 → 03 → 04`. Cada notebook termina em **Validação**. Pré-requisitos: `06_AgentOps`, `04_LLMOps`, `03_Monitoramento_ML` (infra de dashboard/alerta). Tempo: ~5–10 s por notebook; **1 chamada curta de LLM** (`max_tokens=250`) por notebook.

## Resultados validados

- **01**: baseline `deepseek-chat` **R$ 0,002943/exec**; `gpt-4o-mini` R$ 0,001616 (**−45%**); `gpt-4o` 9,2×. 100k/dia: normal **R$ 8.828/mês**, sem budget **R$ 61.166/mês** (69×). Cache de prefixo (system 500, 10k/dia): 0%→R$ 325 → 100%→R$ 163 (**−50%**). `Agente_de_Vendas` 93 req, sem tokens → estimativa (in=400/out=150 → R$ 0,00147/req). Unit: R$ 0,03/usuário/mês (10k req, 500 usuários).
- **02**: regressão `pass_rate=0.75` → custo/útil **+33%**. Pareto: **`gpt-4o-mini + baseline`** único não dominado. Abstenção×erro: revisão 0,5/erro 50 → conservador vence; revisão 10/erro 1 → agressivo vence.
- **03**: alavancas — modelo **−45%** (payback 0,8d), prefix **−18,3%** (3,7d), semantic 30% **−30%** (9,1d), **routing 25% gpt-4o +170% (pior; ROI −R$15.007/mês)**, batching **−50%** offline. Combinação: **−52% / −66% / −76%**; com routing25% **−32% (pior que baseline)**. Break-even `gpt-4o-mini` ≥ 55%.
- **04**: orçamento 4 times **R$ 8.147,64/mês** (`eng-plataforma` 72%, não otimizado). Forecast 6m: linear 8.148 · crescimento 61.871 · **viral 1.979.877**. Anomalia (dia 45 = R$ 3000): threshold `[46]`, z-score `[46]`, **MAD `[7,32,46]`** (2 FP), **explosão `(46, 10.31)`**. Governança: warning 80%/critical 100%/`allow_overage=False`; `vendas` 108% → **CRÍTICO** → bloqueio+exceção.

## Armadilhas conhecidas

**Custos**: preços/câmbio mudam (registre data/taxa); output 4–10× input; `len//4` subestima PT-BR/JSON/URL; `tokens_est_total` não separa in/out; cache de prefixo exige prefixo idêntico no início; mudar prompt invalida; loop sem budget (−91% com budget); histórico `O(N²)`; retry/judge/storage/tools somam; medir por período não por chamada; reconcile `usage` real; `usage` não vem no `chat()` do projetão.

**Custo/útil**: falha não é grátis (`pass_rate=0.75` → +33%); retry dobra; abstenção ≠ erro; erro tem custo externo; "útil" precisa de definição; golden set pequeno infla incerteza; Pareto evita dominados; revisão humana tem SLA; cache muda custo/exec não `pass_rate`; use `usage` real; unit economics é o destino.

**Otimização**: medir antes de otimizar (decompor); alavancas não independentes; cache semântico tem precedência; **routing pode piorar** (no teste +170%); batching só offline; cache hit errado derruba qualidade; `gpt-4o-mini` pode ser pior em tarefa complexa (break-even 55%, meça no golden set); **não some %** (multiplique); ROI inclui engenheiro; ordem: modelo → prefix → budget → semantic → routing → batching.

**FinOps**: orçamento é bottom-up+top-down; cota cobre LLM+judge+embeddings+storage; forecast é ordem de grandeza (viral `(1+2)^5=243×`); showback informa/chargeback cobra (regra de rateio clara); threshold fixo envelhece; **z-score distorce com outlier multi-dia; MAD robusto (mas FP); explosão direta**; guardrail no runtime > dashboard; provider hard limit é último; allowlist de modelos; `allow_overage=false`+exceção com prazo; anomalia por tool; warning com projeção; custo/útil é o KPI final; `eval_baseline=0.875` é pré-fix; `Agente_de_Vendas` sem coluna de tokens.

## Próximos passos

- **`Projetos/`** — migração dos 4 (`00_Diabetes_MLOps`, `01_Deteccao_Fraudes_MLOps`, `02_Sistema_Recomendacao_MLOps`, `03_Assistente_Tecnico_IA`).
- **Capstone MCP "da vida real"** — aplicar tudo (observabilidade + evals + FinOps) sobre o MCP real.
- **EAI_10 fechado nos notebooks**: 7 submódulos, 30/30 notebooks, `Agente_de_Vendas` como case study transversal.

---

**Versão**: 1.0 · **Última atualização**: 2026-12-17

---