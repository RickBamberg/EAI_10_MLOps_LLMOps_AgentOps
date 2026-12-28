# AGENT_CONTEXT — 07_FinOps_e_Custos

## 1. Resumo Executivo

Último submódulo do EAI_10. Transforma "quantos tokens" em **gestão financeira de IA**: anatomia do custo de inferência, **custo por resultado útil** (o KPI que combina custo × qualidade), **otimização** (6 alavancas, ordem de ataque, ROI, combinação multiplicativa) e **FinOps para IA** (orçamento por time, forecast, showback × chargeback, anomalia, governança e guardrails).

**Frase-âncora**: *"Custo por token não decide nada — o KPI é `custo_total / (N × pass_rate)`."* `R$ 0,003/exec` parece nada; em 100k exec/dia, vira R$ 8.828/mês. E sem budget, **o mesmo volume vira R$ 61.166/mês** (`+593%` — a conta do incidente dos 511M tokens do `04_LLMOps`).

**Números-chave validados (Windows 11 / Python 3.11 / preços de referência deepseek/gpt-4o-mini, câmbio ilustrativo USD_BRL=5.40)**:
- Custo/exec normal (`deepseek-chat`): **R$ 0,002943**; otimizado (`gpt-4o-mini`): **R$ 0,001616** (**−45,1%**); `gpt-4o`: R$ 0,02693 (**9,2×** deepseek).
- Tokens ≠ palavras: PT-BR/JSON/URL têm **mais** tokens que `len//4` (ex.: JSON `len//4=18` vs `tiktoken=29`).
- Extrapolação 100k exec/dia: normal **R$ 8.828/mês**; budget(8) **R$ 2.691/mês**; **sem budget (30 passos) R$ 61.166/mês** (**69×** normal).
- Cache de prefixo (system 500 tok, 10k chamadas/dia): 0%→R$ 325/mês, 100%→R$ 163/mês (**−50%**).
- Custo por útil: `pass_rate=0.75` → **+33%** (`1/0.75`); baseline `R$ 0,002943`; regressão `R$ 0,003924`.
- Pareto: **`gpt-4o-mini + baseline`** é o único não dominado; `deepseek + baseline` e `gpt-4o + baseline` dominados.
- Trade-off abstenção × erro: revisão barata (R$0,50) + erro caro (R$50) → conservador vence (`R$1,19` vs `R$4,45`); revisão cara (R$10) + erro barato (R$1) → agressivo vence (`R$0,09` vs `R$1,51`).
- Alavancas: modelo **−45%** (payback **0,8 dia**), prefix cache **−18,3%** (payback **3,7 dias**), semantic cache 30% **−30%** (payback **9,1 dias**), **routing 25% gpt-4o piora +170%** (economia **negativa −R$ 15.007/mês**), batching **−50%** só offline.
- Combinação: conservador **R$ 4.242/mês (−52%)**; agressivo **R$ 2.970/mês (−66%)**; máximo **R$ 2.122/mês (−76%)**; com routing 25% **R$ 11.692/mês (−32% = pior que baseline)**.
- Orçamento 4 times (3,6M exec/mês): **R$ 8.147,64/mês**; `eng-plataforma` 72% (não otimizado).
- Forecast 6 meses: linear R$ 8.148; crescimento 50%/mês R$ 61.871; **viral 200%/mês R$ 1.979.877** (`(1+2)^5 = 243×`).
- Anomalia (60 dias, incidente dia 45 R$ 3000): threshold fixo `[46]`; z-score `[46]`; **MAD `[7, 32, 46]`** (2 FP); **explosão `(46, ratio 10.31)`**.
- Governança: warning 80% / critical 100% / `allow_overage=false`; simulação `vendas` a 108% → **CRÍTICO** → bloqueio + exceção (`FinOps + manager`).

## 2. Estrutura de Arquivos

07_FinOps_e_Custos/   
├── AGENT_CONTEXT.md   
├── README.md    
├── 01_custos_de_inferencia.ipynb    
├── 02_cost_per_useful_agent.ipynb    
├── 03_otimizacao_de_custos.ipynb    
└── 04_finops_para_ia.ipynb   

**Artefatos (em `data/`)**:
- `data/finops/` (opcional) — série de custo diário (`custo_diario.jsonl`), se você gravar.
- `data/agent_ops/` — consumido (read-only) de `06_AgentOps`: `runtime_traces.jsonl`, `security_audit.jsonl`, `eval_baseline.json`, `traces_*`.
- `Agente_de_Vendas/logs/requisicoes.db` — lido (read-only) em `01` para unit economics (sem coluna de tokens → `estimativa` explícita).

## 3. Glossário PT/EN

| PT | EN | Definição curta |
|---|---|---|
| Custo de inferência | Inference cost | `tokens_in×preço_in + tokens_out×preço_out (+ cache_hit)` |
| Tokens in / out | Input / output tokens | Output é **4–10× mais caro** em quase todo provider |
| Cache de prefixo | Prompt caching | Prefixo idêntico no início → input cobrado a 10–25% |
| Cache semântico | Semantic cache | Query similar → não chama LLM (`04/02`) |
| Roteamento | Routing | Query simples → barato; complexa → caro (`04/03`) |
| Budget/memória | Runtime budget / memory | `max_steps`, `Pinned+Window` (`06/01–02`) |
| Batching | Batch API | Requisição assíncrona (24h) → ~50% off (só offline) |
| Custo por execução | Cost per execution | `custo_total / N` |
| **Custo por útil** | **Cost per useful result** | **`custo_total / (N × pass_rate)`** — o KPI |
| `pass_rate` | Pass rate | Fração de execuções que passam na eval (`06/05`) |
| Retry | Retry | Nova chamada ao LLM (dobra custo do item) |
| Abstenção | Abstention | Saída `incerto` (`04/04` v3 = 13,33%) → revisão humana |
| Custo de erro | Error cost | CS/compensação/churn por erro não-recuperável |
| Pareto (qualidade × custo) | Pareto frontier | Pontos não dominados (pass_rate × custo/útil) |
| Alavanca | Lever | Otimização (modelo, cache, routing, budget, batching) |
| Payback | Payback | `custo_implementação / economia_mensal` |
| Orçamento por time | Team budget | Cota mensal (bottom-up: `exec/mês × custo/exec`) |
| Forecast | Forecast | Cenários linear / crescimento / viral |
| Showback / Chargeback | Showback / chargeback | Informa / debita (no `cost_center` do time) |
| Anomalia | Anomaly detection | Threshold fixo / z-score / MAD / explosão (ratio 7d) |
| Governança | Governance | Cota, alerta, `allow_overage`, aprovação, allowlist de modelos |
| Guardrail | Guardrail | Defesa em camadas (runtime, cota, custo/exec, provider) |
| Unit economics | Unit economics | custo/exec → custo/usuário/mês → custo/R$ de receita |

## 4. Padrões do Submódulo

- Setup canônico `shared.bootstrap` + `load_dotenv(..., override=True)`.
- **Preços em USD por 1M tokens** + `USD_BRL` ilustrativo (registre a data/câmbio do orçamento).
- **Fórmula `custo_usd`** com cache hit (`custo_exec(model, tin, tout, cache_hit)`).
- **Tokens**: `tiktoken` (se instalado) com fallback `len//4`; a **fonte de verdade** é o `usage` do provider.
- **`custo/útil = custo_total / (N × pass_rate)`** — sempre reporte com `pass_rate` e `n` do golden set.
- **Proxies explícitos**: quando o log não tem `tokens_in`/`tokens_out`, use 70/30 (input/output) e **declare** "estimativa".
- **Leitura read-only** de `data/agent_ops/` e `Agente_de_Vendas/logs/requisicoes.db` (nunca modifica).
- **`temperature=0.2`**, `max_tokens=250` no insight (1 chamada curta por notebook; o resto é local).
- **Sem depender de `shared/tool_runner.py`** (regra do projeto); sem dependência nova.

## 5. Notebooks — Contexto Detalhado (números reais)

### 5.1 `01_custos_de_inferencia.ipynb`
- Tabela de preços (referência, USD/1M): deepseek-chat 0.27/1.10 (cache 0.07); gpt-4o-mini 0.15/0.60 (0.075); gpt-4o 2.50/10.00 (1.25); claude-haiku/sonnet.
- Sanity 1 chamada (in=300, out=5): deepseek **R$ 0,00047**; gpt-4o-mini R$ 0,00026; gpt-4o **R$ 0,00432**; claude-sonnet **R$ 0,00526**.
- Tokens ≠ palavras: `Adorei o produto...` `len//4=8` vs `tiktoken=11`; JSON `18` vs `29`; URL `14` vs `20`.
- Custo por cenário (`deepseek-chat`, 70/30): Normal (1050 tok) **R$ 0,00294**; Loop (1050) R$ 0,00294; Budget (3200) R$ 0,00897; Error storm (800) R$ 0,00224.
- Providers no Normal: deepseek **R$ 0,00294 (1,0×)**; gpt-4o-mini **R$ 0,00162 (0,55×)**; gpt-4o **R$ 0,02693 (9,2×)**; claude-haiku 4,2×; claude-sonnet 12,7×.
- Extrapolação 100k exec/dia: normal **R$ 8.829/mês**; budget(8) R$ 2.691/mês; **sem budget (30 passos) R$ 61.166/mês**.
- Cache de prefixo (system 500 tok, 10k/dia): 0% **R$ 325/mês** → 100% **R$ 163/mês** (**−49,9%**).
- `Agente_de_Vendas`: `requisicoes=93`; colunas `['id','sessao_id','timestamp','pergunta','resposta','tem_grafico','tem_excel','tools_usadas','iteracoes','duracao_ms']` — **sem coluna de tokens** → `estimativa` (in=400, out=150 → R$ 0,00147/req); 1M req/mês → R$ 1.474,20.
- Unit economics: 10k req/mês, 500 usuários → **R$ 0,03/usuário/mês**; se gpt-4o (18×) → R$ 0,53.

### 5.2 `02_cost_per_useful_agent.ipynb`
- `eval_baseline` lido: `{'n': 8, 'pass_rate': 0.875, ...}` (**pré-fix do q06** — nb 05 salva sem sobrescrever; o fix do q06 fez o real 1.0).
- Fórmula: `custo_por_util = custo_total / (N × pass_rate)`.
- Baseline `pass_rate=1.0` → **R$ 0,002943/útil**; regressão `0.75` → **R$ 0,003924/útil** (**+33%**, `1/0.75`).
- Trade-off abstenção × erro (3 pares):
  - revisão 0,50 / erro 50 → **conservador R$ 1,19** vs agressivo R$ 4,45.
  - revisão 1,50 / erro 5 → conservador R$ 0,34 vs agressivo R$ 0,45.
  - revisão 10 / erro 1 → conservador R$ 1,51 vs **agressivo R$ 0,09**.
- Pareto (6 pontos): **único não dominado = `gpt-4o-mini + baseline` (R$ 0,00162)**; `deepseek + baseline` (0.00294) e `gpt-4o + baseline` (0.02693) dominados; `gpt-4o + regressão` (0.03591) pior.
- `Agente_de_Vendas` (premissas explícitas: pass_rate 1.0, custo/exec R$ 0,002943, retry/abstenção/erro 0): `custo/útil = R$ 0,002943`; 100k/dia → **R$ 8.829/mês**.
- Break-even embutido: `gpt-4o-mini` vence se `pass_rate ≥ 0.55` (com deepseek em 1.0).

### 5.3 `03_otimizacao_de_custos.ipynb`
- Baseline 100k exec/dia `deepseek-chat`: **R$ 8.828,19/mês**; `custo/exec` R$ 0,002943.
- Decomposição: `agent_llm` ~80% do custo; judge (20% sampling) ~10%; storage/tools pequenos.
- 6 alavancas isoladas (100k/dia):
  1. **Modelo `gpt-4o-mini`**: R$ 0,001616 (**−45,1%**) → payback **0,8 dia**.
  2. **Prefix cache 68%**: R$ 0,002404 (**−18,3%**) → payback **3,7 dias**.
  3. **Semantic cache 30%**: R$ 0,002060 (**−30,0%**) → payback **9,1 dias**.
  4. **Routing 25% gpt-4o**: R$ 0,007945 (**+170% = pior**) → **ROI negativo (−R$ 15.007/mês)**.
  5. **Budget/memória**: já aplicado (`−91%` sem budget→com budget; −69% `Pinned+Window` por passo).
  6. **Batching offline**: **−50%** (1M chamadas: R$ 1.083 → R$ 542).
- Prefix cache grid: 0%→R$0,002943; 30%→0,002705; 68%→0,002404; 100%→0,002149.
- Semantic grid: 0%→0,002943; 20%→0,002354; 50%→0,001472; 70%→0,000884.
- Routing grid (base gpt-4o-mini): 0%→R$0,001616; 5%→0,002882 (+78%); 10%→0,004148 (+157%); 25%→0,007945 (+392%); 100%→0,026933 (+1567%).
- Combinação multiplicativa: baseline R$ 8.828 → modelo **R$ 4.848 (−45%)** → +prefix **R$ 4.242 (−52%)** → +sem30 **R$ 2.970 (−66%)** → +sem50 **R$ 2.122 (−76%)** → **+routing25% gpt-4o R$ 11.692 (−32%, pior que baseline!)**.
- Break-even: `gpt-4o-mini` vence se `pass_rate ≥ 54,91%`; cenários (1.0/0.90/0.75/0.60) todos ganham; 0.50 perde.
- Checklist de instrumentação (o que falta): `tokens_in`/`tokens_out` separados, `usage` real, `cache_hit`, `pct_caro`, `retry_rate`, `custo_exec_brl` calculado, alerta de anomalia.

### 5.4 `04_finops_para_ia.ipynb`
- Orçamento bottom-up (4 times, 3,6M exec/mês): `suporte` 500k/70,7%? — **distribuição**: suporte 8,7% (R$ 706,93), vendas 17,4% (R$ 1.413,86), **eng-plataforma 72,2% (R$ 5.885,46)** (não otimizado), pesquisa 1,7% (R$ 141,39); **TOTAL R$ 8.147,64/mês**.
- Forecast 6 meses: linear R$ 8.147,64; crescimento 50%/mês → R$ 61.871,14 (mês 6); **viral 200%/mês → R$ 1.979.876,52** (mês 6; `(1+2)^5=243×`).
- Showback × chargeback: mesmos custos, chargeback debita `cost_center` (`cc-suporte`, `cc-vendas`, `cc-eng`, `cc-pesquisa`).
- Anomalia (60 dias, std 30, incidente dia 45 = R$ 3000): threshold fixo `>600` → `[46]`; z-score `>1382` → `[46]`; **MAD `>346` → `[7, 32, 46]`** (2 falsos positivos + incidente); **explosão ratio 7d > 3 → `(46, 10.31)`**.
  - Observação: o z-score pegou o dia 46 **porque só 1 incidente em 60 dias dilui** no desvio; com incidente multi-dia/tendência, z-score falha. MAD é mais sensível (mas mais FP).
- Governança: warning 80% / critical 100% / `allow_overage=False` / exceção `FinOps + manager`; modelos aprovados por time (`suporte`/`vendas`: deepseek+gpt-4o-mini; `eng`/`pesquisa`: +gpt-4o); 4 guardrails (runtime 06/01, cota, custo/exec, provider hard limit).
- Simulação: `vendas` cota R$ 1.500, gasto R$ 1.620 (108%) → **CRÍTICO** → bloqueio até aprovação.

## 6. Erros Comuns / Armadilhas (todas vivenciadas)

### Custos de inferência (nb 01)
1. **Preços mudam** — a tabela é referência de ordem de grandeza; confirme a vigente e registre data/câmbio no orçamento.
2. **Output é 4–10× mais caro que input** — resposta longa/reasoning encarece rápido.
3. **`len // 4` subestima PT-BR, código, JSON, URLs** — use `tiktoken` ou `usage` do provider (fonte de verdade).
4. **`tokens_est_total` do runtime não separa in/out** — para custo fiel, instrumente separado.
5. **Cache de prefixo exige prefixo idêntico no INÍCIO** — interpolar `data/hora/user_id` no topo quebra.
6. **Mudar `system prompt` invalida o cache** — `prompt_hash` muda → cache antigo não acerta.
7. **Loop sem budget multiplica o custo** — 30 passos 72.750 tok vs budget(8) 6.200 (**−91%**).
8. **Histórico inflado `O(N²)`** — `Pinned+Window`/`SlidingWindow` (`06/02`) cortam.
9. **Retries custam** — cada retry é chamada nova; 429 pode não cobrar, retry cobra.
10. **Judge/evals entram na conta** — 1 chamada por item amostrado; some ao custo do agente.
11. **Storage de traces/checkpoints é custo** — retenção longa + PII compliance.
12. **Ferramentas externas custam fora do token** — SQL/warehouse/APIs pagas; some no `04`.
13. **Modelo caro para tarefa simples** — `gpt-4o` vs `deepseek-chat` ≈ 9–18× (perfil dependente).
14. **Câmbio USD→BRL muda** — orçamento sem data/taxa vira ficção.
15. **"Free tier" não serve para planejar** — rate limit baixo, sem SLA.
16. **Medir por período (dia/mês), não por chamada** — `exec/dia × 30` é o número.
17. **Reconciliar estimativa × `usage` real** — divergência >10–20% = tokenizador/estimativa errados.
18. **`usage` não vem no `chat()` do projetão** — `shared/llm_factory.chat()` retorna só texto; capture `usage` em `_ext2` (sem modificar o existente).
19. **Tokens ≠ "trabalho útil"** — o KPI é custo por útil (`nb 02`).
20. **Loop + histórico = 511M tokens / $14,44** — o FinOps é a resposta de custo ao que o `06` previne.

### Custo por útil (nb 02)
21. **"Custo por token" não decide** — KPI é `custo_total / (N × pass_rate)`; reporte os dois juntos.
22. **Falha não é grátis** — paga 100% e ganha 0 útil; `pass_rate=0.75` → **+33%**.
23. **Retry dobra custo do item**; loop sem budget é retry em escala.
24. **Abstenção (`incerto`) não é erro** — vai para revisão humana (custo).
25. **Erro não-recuperável tem custo externo** (CS/compensação/churn) — `error_rate × custo_erro`.
26. **"Útil" precisa de definição** — passou na eval? +budget? +satisfação? A conta muda.
27. **Golden set pequeno infla incerteza** — `n=8` (06/05) com 1 falha = 0.875; amplie (≥50) antes de decidir.
28. **`pass_rate` do case study (13/13) é do EAI_09** — em produção pode cair; não congele o 100%.
29. **`Agente_de_Vendas` não tem coluna de tokens** — custo é `estimativa`; instrumente `usage`.
30. **Pareto: evite pontos dominados** — modelo caro + pass_rate baixo é dominado por barato + alto.
31. **Modelo caro nem sempre ganha** — se `pass_rate` igual, o barato vence; se o caro sobe 5% mas custa 18×, não paga.
32. **Revisão humana é cara e tem SLA** — dimensionar capacidade, não só dinheiro.
33. **Retry do erro certo** — 429/timeout (transitório) sim; "resposta errada" precisa eval/gate, não retry cego.
34. **Cache do prefixo muda custo/exec, não `pass_rate`** — combine os dois eixos do Pareto.
35. **Custo por útil não é estático** — mude com volume/modelo/prompt/golden set; meça série temporal (`04`).
36. **`custo_erro` difícil de medir e fácil de ignorar** — subestimar escolhe "forçar" quando deveria "abster".
37. **Não compare custo/útil entre tarefas diferentes** — normalize pela mesma tarefa.
38. **Use `usage` real, não `len//4`** — o custo/útil herda o erro.
39. **Câmbio e preço mudam** — fixe taxa/data no relatório.
40. **Unit economics é o destino** — custo/útil → custo/usuário/mês → custo/R$ de receita.

### Otimização (nb 03)
41. **Otimizar antes de medir é desperdício** — decomponha (agent_llm ~80%).
42. **Alavancas não são independentes** — prefix cache em `gpt-4o-mini` (50% do input) ≠ `deepseek-chat` (26%).
43. **Cache semântico tem precedência** — hit não paga LLM nem prefixo.
44. **Routing pode piorar** — `pct_caro=25%`, `caro=9× barato` → 3× o barato; no teste, **+170%**.
45. **Batching NÃO se aplica a tempo real** — só offline (24h).
46. **Cache de prefixo exige prefixo idêntico no início**; **mudar prompt invalida**.
47. **Cache semântico hit errado = qualidade cai** — embedding semântico + threshold calibrado + `hit_correctness`.
48. **`gpt-4o-mini` pode ser pior em tarefas complexas** — break-even 55%; **meça no golden set real**.
49. **Não some %** — `−45% + −18% ≠ −63%`; multiplique (`0.55 × 0.82 = 0.451` → −55%).
50. **ROI de self-hosted inclui engenheiro** — payback em dias (modelo 0,8d; prefix 3,7d; semantic 9,1d; routing **não paga**).
51. **Otimizar sem `pass_rate` = economizar quebrando o produto** — KPI é custo/útil.
52. **`tokens_est_total` não separa in/out**; **`usage` real é fonte de verdade**.
53. **Preços/câmbio mudam** — registre data/taxa.
54. **Alerta de anomalia previne o 511M** — sem isso, descobre depois.
55. **"Free tier" não serve para planejar**.
56. **Uma alavanca pode derrubar `pass_rate`** — sempre avalie contra o golden set.
57. **Custo por execução é pequeno e engana** — `R$ 0,003/exec` × 100k/dia = R$ 8.829/mês.
58. **Ordem de ataque**: modelo → prefix cache → budget/memória → semantic → routing → batching.

### FinOps para IA (nb 04)
59. **Orçamento não é chute** — bottom-up (`exec/mês × custo/exec`) + top-down; documente premissas.
60. **Cota cobre LLM + judge + embeddings + storage** — não só LLM.
61. **Ferramentas externas fora da cota de IA** — ou separe "direto × indireto".
62. **Forecast é ordem de grandeza** — revisar mensal e em eventos.
63. **Crescimento de volume e custo unitário multiplicam** — 10× volume sem otimização = 10× custo.
64. **Showback informa; chargeback cobra** — não faça chargeback sem regra de rateio clara (por execução/usuário/feature).
65. **Infra compartilhada precisa de regra** (ex.: por nº de execuções totais).
66. **Threshold fixo envelhece** — combine com MAD/explosão.
67. **Z-score distorce com o outlier** — 1 incidente em 60 dias dilui (pegou o dia 46); multi-dia/tendência faz falhar; **MAD** é robusto.
68. **MAD pode ter falsos positivos** — no teste, dias 7 e 32 (~346 com `3×MAD`) além do 46; combine com explosão.
69. **Explosão (`ratio vs 7d`) é o alerta mais direto** — "o que mudou hoje?".
70. **Anomalia de custo ≠ de volume** — bug (loop/retry) ou tráfego legítimo (campanha); investigue (trace, `args_hash`).
71. **Guardrail no runtime > no dashboard** — `max_steps` (`06/01`) corta antes; dashboard mostra depois; use os dois.
72. **Provider hard limit é o último guardrail** — se o código falhar, o provider corta.
73. **Allowlist de modelos por time** — evita `gpt-4o` para tudo sem justificativa.
74. **`allow_overage=false` + exceção com aprovação** — bloqueio automático + exceção explícita (quem, até quando).
75. **Exceção precisa de prazo** — "ampliado 7 dias" (não "para sempre").
76. **Anomalia por tool, não só total** — uma tool pode dominar (ex.: `sql_query`).
77. **Warning sem contexto** — "80% da cota" com 2 dias é normal; use projeção (`gasto_acumulado/dias × 30`).
78. **Custo/útil é o KPI final** — orçamento/forecast/chargeback são ferramentas.
79. **Sem série temporal, não há tendência** — `custo_diario.jsonl` ou Prometheus/counter é a base.
80. **`eval_baseline.json` = 0.875 (pré-fix do q06)** — nb 05 não sobrescreve; o `pass_rate` real ficou 1.0 depois do fix; reporte "baseline pré-fix" ou regrave.
81. **`Agente_de_Vendas` `requisicoes=93` sem coluna de tokens** — `estimativa` explícita (in=400/out=150).
82. **LLM insight foi mais cauteloso que os números** — recomendou "chargeback gradual" e "validar limites em produção antes de escalar"; leve a sério.

## 7. O que não está aqui

- Custo por token/execução detalhado → `07/01`
- Trade-off abstenção × erro e Pareto → `07/02`
- Alavancas e ROI → `07/03`
- Runtime/memória/segurança/traces/eval → `06_AgentOps`
- Cache semântico/roteamento → `04_LLMOps/02–03`
- Dashboards/alertas (infra) → `03_Monitoramento_ML/03`
- Migração dos 4 projetos → `Projetos/`
- Capstone MCP "da vida real" → pós-EAI_10

## 8. Conexões com outros módulos

**Vem de**: `06_AgentOps` (runtime, memória, traces, eval), `04_LLMOps` (cache, routing, incidente 511M), `03_Monitoramento_ML` (dashboards/alertas), `01_Fundamentos` (gate/CI/CD), `02_ML_Production` (deploy).
**Vai para**: `Projetos/` (migração dos 4: `00_Diabetes`, `01_Fraudes`, `02_Recomendacao`, `03_Assistente_Tecnico_IA`) e **capstone MCP "da vida real"** (observabilidade + evals + FinOps).

**`Agente_de_Vendas` como case study**: `logs/requisicoes.db` (93 req, sem tokens → `estimativa`), `avaliacao_do_agente.ipynb` (13/13 → `pass_rate=1.0`), `SYSTEM_PROMPT` versionado (`04`), `historico`/`iteracoes` (`06`), incidente 511M tokens (`04`).

## 9. FAQ

**P1. Qual o KPI de FinOps?** `custo_por_util = custo_total / (N × pass_rate)` (nb 02). Custo/token e custo/exec são diagnósticos.
**P2. Qual o modelo mais barato?** Depende do **perfil de tokens**; no nosso (735 in/315 out), `gpt-4o-mini` é 45% mais barato que `deepseek-chat`. Break-even: `gpt-4o-mini` vence se `pass_rate ≥ 55%`. Confirme a tabela vigente.
**P3. Cache de prefixo economiza quanto?** Depende do ratio output/input: classificação (out curto) ~50%; agente (out longo) ~18%. System fixo no topo; não interpolar `data/user_id` no início.
**P4. Routing vale a pena?** Só se o caro resolve o que o barato não resolve. No teste, `pct_caro=25%` com `gpt-4o` **piorou +170%**. Se `gpt-4o-mini` serve tudo, **não route**.
**P5. Batching?** −50%, mas só para **offline** (24h). Não se aplica a tempo real.
**P6. Abstenção (`incerto`) ou forçar resposta?** Depende de `custo_revisao` vs `custo_erro`: revisão barata + erro caro → abstenção; revisão cara + erro barato → forçar.
**P7. Qual a ordem de ataque das alavancas?** Modelo (0,8d payback) → prefix cache (3,7d) → budget/memória (já feito no 06) → semantic (9,1d) → routing (calcule) → batching (só offline).
**P8. Como orçar por time?** Bottom-up (`exec/mês × custo/exec`) + top-down (quota do total); cota cobre LLM+judge+embeddings+storage; warning 80%/critical 100%; `allow_overage`.
**P9. Showback ou chargeback?** Showback informa (adoção); chargeback debita (maturidade). Chargeback precisa de regra de rateio clara.
**P10. Forecast?** Linear (baseline), crescimento (+50%/mês), viral (10×/mês). `(1+2)^5 = 243×` — a exponencial é brutal; revisar mensalmente.
**P11. Como detectar anomalia de custo?** Combine threshold fixo (governança), MAD (robusto), explosão (`ratio vs 7d > 3`). Z-score distorce com outlier multi-dia/tendência.
**P12. Como prevenir o incidente dos 511M?** Budget no runtime (`06/01`) + alerta de anomalia + provider hard limit. O `07` é a resposta de custo ao que o `06` previne.
**P13. `eval_baseline` está 0.875 — por quê?** É a baseline **pré-fix do q06** (nb 05 não sobrescreve). O `pass_rate` real ficou 1.0 após o fix; reporte "baseline pré-fix" ou regrave.
**P14. `Agente_de_Vendas` tem tokens no log?** Não (colunas sem `token`). Usamos `estimativa` (in=400/out=150). Instrumente `usage` real em produção.
**P15. O que falta para fechar o EAI_10?** `Projetos/` (4 migrações) e o capstone MCP "da vida real" (observabilidade + evals + FinOps). Os 7 submódulos de notebooks (30/30) estão fechados.

## 10. Tags de Busca

`finops` `custo-inferencia` `input-output` `cache-prefixo` `cache-semantico` `roteamento` `batching` `tokens-vs-palavras` `tiktoken` `usage` `custo-por-util` `pass-rate` `retry` `abstencao` `erro` `pareto` `alavancas` `roi` `payback` `combinacao-multiplicativa` `orcamento` `forecast` `showback` `chargeback` `anomalia` `mad` `zscore` `explosao` `governanca` `guardrail` `provider-hard-limit` `allowlist-modelos` `unit-economics` `511m-tokens` `agente-de-vendas` `eai-10-fechamento`

---

**Versão**: 1.0
**Módulo pai**: EAI_10_MLOps_LLMOps_AgentOps
**Submódulo**: 07_FinOps_e_Custos
**Última atualização**: 2026-12-17

---