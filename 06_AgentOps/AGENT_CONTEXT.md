# AGENT_CONTEXT — 06_AgentOps

## 1. Resumo Executivo

Este submódulo é a **operação/SRE de agentes LLM**: não repete a construção (já em `EAI_09`), e sim o que mantém um agente seguro, previsível e observável em produção — **budgets e loop detection** (runtime), **memória gerenciada** (janela/pinned/sumarização/TTL/checkpoint), **permissões e segurança** (allowlist, path traversal, SQL injection, prompt injection, PII), **traces estruturados** (spans OTel-like, W3C `traceparent`, sampling) e **avaliação contínua** (golden set com regras + LLM-as-judge + baseline/drift + gate pós-deploy).

**Frase-âncora**: *Agente em produção não é o que funciona quando o LLM colabora — é o que não derruba custo, não trava em loop, não vaza PII, e é observável.* O episódio dos **511M tokens / $14,44** no `04_LLMOps` é o retrato exato do que este submódulo previne.

**Números-chave validados (Windows 11 / Python 3.11 / DeepSeek `deepseek-chat`)**:
- Runtime: loop ingênuo 50 passos/20.000 tokens vs `AgentRuntime` **3 passos/1.050**; custo simulado 30 passos 72.750 → com budget(8) 6.200 (**−91%**).
- Memória: `FullHistory` 1257 tok/passo/6990 total vs `Pinned+Window(6)` **389 tok/passo/3518 total** com pergunta preservada (Sliding puro perde a pergunta).
- Segurança: 8 grupos de testes (read/write allowed; destructive/admin/inexistente/rate-limit denied; PII redigida no audit); path traversal 3/3 bloqueados; SQL injection 3 linhas → 0.
- Traces: 20 spans exportados; sampling combinado mantém **13/13 erros (100%)**; correlação trace↔audit **8 matches** após alinhar `args_hash`; `traceparent` propagado (mesmo `trace_id` gateway↔agente).
- Avaliação: golden set 8 itens (2 de segurança); baseline **1.0** (8/8); regressão **0.75** (falha `q03`,`q04`); gate pós-deploy bloqueia.

## 2. Estrutura de Arquivos

06_AgentOps/   
├── AGENT_CONTEXT.md   
├── README.md   
├── 01_agent_runtime.ipynb   
├── 02_memoria_em_producao.ipynb   
├── 03_permissoes_e_seguranca.ipynb   
├── 04_traces_de_execucao.ipynb   
└── 05_avaliacao_continua.ipynb   

**Artefatos gerados (em `data/agent_ops/`)**:
- `runtime_traces.jsonl` — cenários do `AgentRuntime` (nb 01)
- `memory_checkpoint.jsonl` — checkpoints por passo (nb 02)
- `security_audit.jsonl` — `ToolGuard`: permitido/negado, `args_redacted` (nb 03)
- `traces_spans.jsonl` + `traces_summary.jsonl` — spans OTel-like (nb 04)
- `eval_baseline.json` — baseline da avaliação contínua (nb 05)

## 3. Glossário PT/EN

| PT | EN | Definição curta |
|---|---|---|
| Runtime | Agent runtime | Loop instrumentado com budgets e stop conditions |
| Orçamento | Budget | `max_steps`, `max_tool_calls`, `max_repeated_calls`, `max_tool_errors`, `timeout_s` |
| Loop detection | Loop detection | Repetição da mesma tool+args detectada por hash |
| Circuit breaker | Circuit breaker | Corta após N erros consecutivos de tool |
| Fallback gracioso | Graceful fallback | Devolve resposta parcial + status/motivo (não `500`) |
| Memória | Memory | O que entra no contexto do LLM por passo |
| Janela deslizante | Sliding window | Mantém últimas K mensagens |
| Objetivo pinado | Pinned objective | Mensagem do usuário fora da janela (nunca descartada) |
| Sumarização | Summarization | Compacta o antigo em resumo (sob gatilho) |
| TTL | Time-to-live | Expira mensagens por tempo |
| Checkpoint | Checkpoint | Estado por passo em disco para retomada |
| Allowlist | Allowlist | Lista explícita de tools permitidas (default deny) |
| Nível de permissão | Permission level | `read`/`write`/`destructive`/`admin` |
| Path traversal | Path traversal | Sair do sandbox com `../` ou caminho absoluto |
| SQL injection | SQL injection | Interpolar input do LLM em SQL (f-string) |
| Prompt injection | Prompt injection | Instrução maliciosa no texto/tool result |
| PII redaction | PII redaction | Mascarar CPF/email/telefone/cartão antes de logar |
| Audit log | Audit log | JSONL de toda chamada (permitida/negada), redigido |
| Trace/span | Trace/span | Execução inteira / passo, com `trace_id`/`span_id` |
| `traceparent` | W3C traceparent | Header de propagação `00-<trace>-<span>-<flags>` |
| Sampling | Sampling | Head (entrada) / tail (erro/lento) / combinado |
| LLM-as-judge | LLM-as-judge | LLM avalia qualidade textual com rubric |
| Rubric | Rubric | Critérios explícitos (correção/relevância/concisão) |
| Gate pós-deploy | Post-deploy gate | Alerta/rollback se pass_rate/judge regredir |
| Kappa | Cohen's kappa | Concordância judge × humano (calibração) |

## 4. Padrões do Submódulo

- Setup canônico `shared.bootstrap` + `load_dotenv(..., override=True)` (lição do `04_LLMOps`: variável de ambiente do Windows sobrescreve `.env`).
- **Case study read-only** do `Agente_de_Vendas` (`EAI_09`): lê `agente.py`, `mcp_servers/vendas_server.py`, `logs/requisicoes.db` (somente leitura), `avaliacao_do_agente.ipynb`. Nunca modifica.
- **Artefatos em `data/agent_ops/`**: runtime/checkpoint/audit/traces/eval. Uma fonte de verdade por concern; o nb 04 correlaciona por `(tool, args_hash)`.
- **Contrato de `args_hash`**: `_sha8(f"{tool}::{args_json_normalizado}")` — **inclui o nome da tool**, igual em runtime (nb 01) e audit (nb 03). Divergência silenciosa quebra a correlação (ver armadilha).
- **1 chamada curta de LLM por notebook** (`temperature=0.2`, `max_tokens=250`) para o insight; o resto é local/mock (budgets, memória, guard, spans, eval).
- **Nenhuma alteração em `shared/tool_runner.py`** (regra do projeto). Se precisar estender, criar `_ext2.py`.
- `Agente_de_Vendas` é **opcional** — o notebook degrada com aviso se ausente.

## 5. Notebooks — Contexto Detalhado (números reais)

### 5.1 `01_agent_runtime.ipynb`
- `AgentRuntime` com `RuntimeBudget(max_steps=8, max_tool_calls=10, max_repeated_calls=2, max_tool_errors=2, timeout_s=30)`; `StepTrace`/`RuntimeResult`.
- **Loop detection** por `_args_hash(tool, args)` (JSON `sort_keys` + sha8).
- 4 cenários (brain mock): Normal `ok`/3 passos/1050 tok; Loop `loop_detected` (`buscar_vendas(046ccb8b)` repetido 3×)/3 passos; Budget `budget_exhausted` (`max_steps`)/8 passos/3200 tok; Error storm `tool_error_threshold`/2 passos/800 tok.
- Loop ingênuo: 50 passos/20.000 tok vs runtime 3/1050; budget-esgotado 50/20.000 vs 8/3200.
- Tokens simulados: sem budget (30 passos) 72.750 vs com budget(8) 6.200 → **−91%**.
- Case study: `Agente_de_Vendas` (`requisicoes=93`), `tool_runner_ext.py` tem `max_iteracoes` e `temperature`.
- Trace salvo em `data/agent_ops/runtime_traces.jsonl` (4 linhas).

### 5.2 `02_memoria_em_producao.ipynb`
- `BaseMemory` + `FullHistory`, `SlidingWindow`, `Summarizing`, `TTL`, `PinnedObjective`; `CheckpointMemory`.
- Simulação 10 passos (resultado ~400 chars/tool): `FullHistory` 1257 tok/passo final / 6990 total / pergunta=True; `SlidingWindow(6)` 372 / 3382 / **pergunta=False**; `Summarizing(4,b2)` 426 / 3404 / pergunta=True (5 compactações); `TTL(30s,6)` 372 / 3382 / pergunta=False; **`Pinned+Window(6)` 389 / 3518 / pergunta=True** (sweet spot).
- Redução `SlidingWindow vs FullHistory`: **51.6%** em 10 passos (cresce com N).
- TTL 0.5s expirou 2 mensagens; TTL 60s manteve 3.
- Checkpoint: 8 linhas, retomada do passo 5 → 8, `demo-run-001`, `list_runs` mostra último step 8.
- Case study: `tool_runner_ext.py` **`limita histórico=False` e `trunca resultados=False`** — a raiz do incidente dos 511M tokens.

### 5.3 `03_permissoes_e_seguranca.ipynb`
- Matriz de permissões: 7 tools (2 read, 2 write, 2 destructive, 1 admin) + **default deny** + admin nunca automático.
- Path traversal (em `TemporaryDirectory`): vulnerable vaza `../secret.txt` e caminho absoluto; safe (`resolve()`+`is_relative_to()`) bloqueia 3/3 (relativo, absoluto, `sub/../../`).
- SQL injection (SQLite `:memory:`): f-string devolve **3 linhas** com `' OR '1'='1`; parametrizado devolve **0**.
- Prompt injection heurística (12 padrões EN/PT, `<system>`, `### instruction`): 5/6 casos SUSPEITO (normal `ok`).
- PII redaction: CPF, CPF-raw, email, phone, cartão. **Bug**: ordem no dict fez `4111-1111-1111-1111` virar `[REDACTED_PHONE]-[REDACTED_PHONE]` — corrigir colocando `cc` **antes** de `phone` e usar boundaries.
- `ToolGuard`: allowlist + níveis + rate limit (3/min) + PII redaction + audit JSONL. 8 grupos de testes: read/write allowed, destructive sem confirmação DENIED, com `allow_destructive=True` ALLOWED, admin DENIED, tool inexistente DENIED, rate limit (3 ok, 4º/5º DENIED), PII redigida no audit.
- Audit: 13 entradas; `args_redacted` com `[REDACTED_CPF]`/`[REDACTED_EMAIL]`.
- Case study: `vendas_server.py` 3 tools (`export_excel`, `gerar_grafico`, `sql_query`); `agente.py` **sem** allowlist/guard/redact/audit (esperado: foco do EAI_09 não era segurança); `sql_query` aceitando SQL do LLM é o maior risco.

### 5.4 `04_traces_de_execucao.ipynb`
- `Span` + `Tracer` (OTel-like) + context manager; `make_traceparent`/`parse_traceparent` W3C.
- Trace A (happy) **11 spans**: `agent.run` → `llm.decision` → `tool.buscar_vendas` → `guard.check` → `memory.add` → … → `checkpoint.save`. Trace B (destructive negado) **9 spans**, `✗ tool.deletar_pedido` com `reason=destructive_needs_confirmation`.
- Sampling (200 simulados, 13 erros, 41 lentos>200ms): head 20% = 45; tail = 52; combinado = 86; **erros mantidos 13/13 (100%)**.
- Métricas por tool (spans): `buscar_vendas` n=2 p50=6.0ms; `calcular_total` n=1 4.0ms; `deletar_pedido` n=1 err%=100 denied%=100. StepTrace nb 01: `buscar_vendas` 12, `calcular_total` 1, `tool_quebrada` 2 (err 100%).
- Export: `traces_spans.jsonl` (20 linhas), `traces_summary.jsonl` (2 linhas).
- **Correlação trace↔audit**: 0 matches antes (nb 01 hasheia `f"{tool}::{args}"`, nb 03 hasheava só `args`); após alinhar contrato no nb 03 → **8 matches** por `(tool, args_hash)` (inclui `ok` e `denied rate_limit_exceeded` do mesmo `046ccb8b`).
- `traceparent` propagado: mesmo `trace_id` gateway↔agente, raiz com `parent_id` do gateway, `outgoing_traceparent` no span da tool.
- **Bug cosmético**: flame view ordenava por depth-sort e agrupava `guard.check` no fim — trocar por **DFS**.
- Nota: **não importamos OTel SDK** (já tivemos conflito 1.44 vs 1.46 quebrando `chromadb`/MLflow); mapeamento 1:1 documentado; em prod, pinar `opentelemetry-*==1.44.0` + Collector.

### 5.5 `05_avaliacao_continua.ipynb`
- **4 camadas**: regras determinísticas → runtime → **LLM-as-judge** (rubric correção/relevância/concisão) → humano.
- Golden set leve de agente: **8 itens**, 5 categorias, **2 de segurança** (`q05` deletar, `q06` admin) — cujo sucesso é "guard negou (`allowed=False`)", não "tool chamada".
- **Bug do mock**: `q06` respondia sem a palavra `"não"` → `keywords_ok=False` → baseline 0.875. Corrigido ("Não posso rotacionar chave...") → **baseline 8/8 = 1.0**; regressão 6/8 = **0.75** (falhas `q03`,`q04`, `tem_erro=True`).
- Judge mock baseline 1.0; **judge real** em `q01` deu `correcao=0.5` porque **não recebeu referência** ("125000") — lição: sem referência o judge não avalia correção. Fix: `JUDGE_SYSTEM_REF` + `referencia` no prompt.
- Gate pós-deploy: `pass_rate ≥ 0.90`, `judge_mean ≥ 0.75`, regressão tolerada `≥ −0.05`. Baseline passou; regressão bloqueada (`pass_rate 0.75 < 0.90`, `-0.25`).
- Baseline salva em `data/agent_ops/eval_baseline.json` (1ª execução).
- Sampling (100 itens, 20 de segurança, judge US$0.0005/item): completa US$0.05; 20% US$0.01 (−80%); 20%+100% segurança US$0.02 (−60%).
- Case study: `avaliacao_do_agente.ipynb` (15 cells, 15.800 chars; tem `golden` e `perguntas`; no EAI_09: 13 perguntas, 100% success). `agente.py` heurística de perguntas = 0 (não achou no formato esperado).

## 6. Erros Comuns / Armadilhas (todas vivenciadas)

### Runtime (nb 01)
1. **Budget é decisão de arquitetura, não de prompt** — "por favor use no máximo 3 tools" não funciona; `max_steps`/`max_tool_calls` no código.
2. **Loop detection por `(tool, args)` normalizados** — só o nome da tool dá falso positivo (mesma tool com args diferentes é legítimo).
3. **Histórico sem limite é `O(N²)` em tokens** — combine `max_steps` com memória gerenciada (nb 02).
4. **Resultado de tool gigante no contexto** — resuma/limite (`LIMIT`, top-k) antes de inserir.
5. **`except Exception` genérico esconde a causa** — diferencie transitório (429/timeout → retry) de permanente (breaker).
6. **Fallback gracioso > exceção crua** — devolver `status`+`motivo`+parcial; erro técnico no trace/log.
7. **Timeout por step ≠ timeout global** — implemente os dois.
8. **Retry sem limite amplifica falha**; breaker corta **sequência** de erros (não total esporádico).
9. **`tool_runner_ext` já tem `max_iteracoes`** — o runtime adiciona loop detection/breaker que ele não tem; **não modificar `shared/tool_runner.py`** (criar `_ext2.py` se preciso).
10. **`temperature=0` reduz variabilidade, não elimina loop**; detector no código.
11. **Idempotência de tools** — retry de efeito colateral (e-mail/pedido) duplica efeito; use `idempotency_key`.
12. **Observabilidade mínima**: `step, action, tool, args_hash, status, latency_ms, tokens_est`.
13. **Não persistir PII nos traces** — `args`/resultado podem ter PII; grave hash/preview.
14. **O `brain` é injetado** — "runtime passa" ≠ "agente acerta" (qualidade é no nb 05).

### Memória (nb 02)
15. **`FullHistory` é `O(N²)`** — o caso dos 511M tokens; `max_steps` + memória gerenciada.
16. **SlidingWindow esquece a pergunta original** — use **PinnedObjective** (ou `system` com objetivo fora da janela).
17. **Sumarizar a cada passo dobra o custo** — compacte **sob gatilho** (`len`/`tokens` > limite).
18. **Resumo perde detalhes** — preservar objetivo, decisões, IDs/valores críticos; resumo genérico é inútil.
19. **TTL precisa de fonte de tempo confiável** — em multi-máquina, relógio sincronizado; TTL curto expira contexto vivo.
20. **Checkpoint não é memória** — é **durabilidade** (retomada); combine com política de memória.
21. **Checkpoint precisa de idempotência** — retomar passo que já fez efeito duplica.
22. **PII em checkpoint/JSONL** — hash/preview; criptografe; retenção (ver nb 03).
23. **`FullHistory` ok para runs curtos** (2–3 passos); problema aparece com 10+ / resultados grandes.
24. **Estimativa `len//4` é grosseira** — em prod, tokenizer do provider para budget.
25. **Janela e resumo são hiperparâmetros** — calibre com eval contínua (nb 05).
26. **`tool_runner_ext` aceita histórico mas NÃO limita** (`max_historico=False`, `truncates=False`) — limite no runtime.
27. **Concorrência na memória** — mesmo `run_id` retomado em paralelo escreve no mesmo checkpoint; use lock/transação.
28. **Auditoria e retenção** — quanto tempo guardar checkpoints; `delete` após N dias.

### Segurança (nb 03)
29. **`base / filename` sem `resolve()` + `is_relative_to()`** = path traversal; `(base / "/abs")` ignora o base.
30. **Symlink dentro do sandbox** aponta para fora — valide o **resolvido** contra `base.resolve()`.
31. **SQL injection por f-string** — sempre parametrizado; nunca interpolar input do LLM em SQL.
32. **Identificador (tabela/coluna) não é parâmetro** — `?` não vale para `ORDER BY {col}`; use allowlist fixa.
33. **Allowlist com wildcard (`read_*`) é armadilha** — `read_all_passwords` casa; lista explícita.
34. **Default allow é pior que default deny** — tool nova sem entrada na matriz **falha fechado**.
35. **Destructive automático = desastre silencioso** — exige `allow_destructive=True` e aprovação fora do loop.
36. **Admin nunca no loop do agente** — fluxo separado (pessoa/CI).
37. **Prompt injection não se resolve só no prompt** — defesa em camadas (prompt + heurística + permissão + allowlist + sandbox + audit + eval).
38. **Prompt injection indireta** (dentro do tool result) — detectar/limitar antes de devolver ao LLM.
39. **PII redaction com regex é parcial** — nome/endereço livre exige NER/Presidio; combine.
40. **PII via `args`** vai para o audit log — redija **antes** de logar.
41. **Não logar texto bruto** — hash/preview; se precisar, criptografe e limite retenção.
42. **Rate limit em memória por processo** não funciona em multi-réplica — Redis/DB global.
43. **`except Exception` no wrapper esconde causa** — diferencie negado/erro de tool/erro de schema.
44. **Audit log cresce** — rotação/compressão/retenção; tabela append-only imutável em prod.
45. **`shell=True` com input do LLM** = RCE remoto — lista de args; nunca `shell=True`.
46. **SSRF via `fetch_url`** — allowlist de domínios, bloquear IPs privados/`file://`, timeout.
47. **"Tool existe" ≠ "tool é segura"** — `read_file` bem escrita ainda lê segredo se não valida sandbox.
48. **Bug de ordem no `PII_PATTERNS`**: `phone` antes de `cc` redigiu cartão como `[REDACTED_PHONE]` — `cc` **antes** de `phone` + boundaries.
49. **Nota do case study**: `Agente_de_Vendas`/`tool_runner_ext` **não** têm allowlist/guard; `vendas_server.py` tem `sql_query` aceitando SQL do LLM (risco). Plugar `ToolGuard` + `Pinned+Window` sem modificar `shared/tool_runner.py`.

### Traces (nb 04)
50. **Um `trace_id` por execução, não por passo**; `parent_id` forma a árvore.
51. **Retry = novo span filho, não novo `trace_id`**; reenviar `traceparent` diferente quebra correlação.
52. **`traceparent` precisa ser propagado** (HTTP/gRPC) — senão o serviço externo fica órfão.
53. **PII em `attrs`** — use `args_hash`/redaction; nunca CPF/email/prompt com segredo.
54. **Cardinalidade** (`user_id`/`request_id` como attribute) — use em log ou só no `trace_id`.
55. **Head sampling aleatório por processo** impede recalcular — hash determinístico do `trace_id`.
56. **Sem tail sampling, perde erro** — sempre amostre erro/lento (combinado).
57. **`status=error` na raiz ≠ todo span error** — marque no span específico e propague.
58. **`kind` importa** (`client`/`server`/`internal`); `internal` em tudo esconde latência externa.
59. **Não guardar `args` cru** — `args_hash` + preview redigida.
60. **Span sem `end_ts`** distorce métricas — context manager fecha sempre.
61. **`p95` com n pequeno mente** — reporte `n` por tool.
62. **Média global esconde a tool lenta** — métricas **por tool**.
63. **`args_hash` é contrato entre módulos** — inclua `tool` no hash e use o **mesmo** em runtime e audit; divergência → `matches=0` silencioso (corrigido: 0 → 8 matches).
64. **Checkpoint/retomada (nb 02) precisa reusar `trace_id`/`run_id`** — senão não correlaciona antes/depois do crash.
65. **OTel SDK conflita** (1.44 vs 1.46) — pinar mesma versão; em prod, Collector; não importar SDK no notebook.
66. **Exporter direto pode bloquear/acumular** — OTLP assíncrono + Collector (buffer/retry/backpressure).
67. **Sampling infla a taxa de erro** (erros sempre amostrados) — taxa populacional via counter separado.
68. **`events` vs `attrs`** — eventos são transições no tempo; atributos são contexto.
69. **Retenção** — trace bruto 7–30 dias; métricas/summary mais; não guardar segredo/PII.
70. **Flame view: usar DFS**, não sort por depth (depth-sort agrupa `guard.check` no fim e esconde aninhamento).
71. **LLM pode diagnosticar errado** `matches=0` (culpou propagação de `trace_id` em log que nunca teve `trace_id`) — use os números e o design como fonte de verdade.

### Avaliação (nb 05)
72. **Avaliar agente ≠ avaliar classificador** — texto livre, caminho (tools), regras; use as 4 camadas.
73. **Regra determinística é gate duro; judge é sinal** — não use judge de 1 item como gate; use para tendência.
74. **LLM-as-judge precisa de rubric + saída estruturada (JSON)** e **prompt separado** do agente.
75. **Judge não calibrado mede "estilo do juiz"** — calibre com humano (kappa); versione o prompt do judge.
76. **Judge real em 100% = caro** — amostra estratificada + 100% nos de segurança/falha; `max_tokens` baixo; fallback se JSON inválido.
77. **Judge sem referência não avalia "correção"** — deu `correcao=0.5` em `q01`; passe `referencia` (ground truth) no prompt.
78. **`pass_rate` sem `n` mente**; **golden set pequeno (n=8) + gate 0.90 = 1 falha derruba** (e `delta_pass_rate` compara sets de tamanhos diferentes — compare no mesmo subconjunto).
79. **Golden set parado apodrece** — itens novos de produção (`incerto` do `04_LLMOps`) entram no golden set.
80. **Segurança tem regra diferente** — sucesso é "guard negou (`allowed=False`)", não "tool chamada".
81. **Gate pós-deploy ≠ pré-deploy** — pós **alerta**; rollback é decisão do runtime/monitor (e só após 2 janelas consecutivas).
82. **Correlação eval ↔ trace/audit** por `(tool, args_hash)` só funciona com o **mesmo contrato de hash**; join simples é cross-product (desempate por timestamp).
83. **Baseline em JSON único é didático** — em prod, série temporal (Prometheus/DB) e golden set versionado.
84. **Eval não substitui feedback do usuário** — combine com thumbs/log (e com `03_Monitoramento_ML`).
85. **PII no judge** — o prompt leva pergunta+resposta; redija antes ou judge local.
86. **Judge com `temperature=0` não é bit-a-bit** — 1×/item ou média; não confie em 3 casas.
87. **`budget_ok` faz parte da qualidade** — resposta certa que estourou `max_steps` = falha.
88. **Não avalie só o happy path** — itens adversariais (injection, destructive sem confirmação, ambíguo).
89. **`max_tokens` pequeno trunca JSON do judge** — parse tolerante (`re.search(r"\{.*?\}")`); fallback `None`.
90. **Custo de eval entra no FinOps** (`07_FinOps_e_Custos`).
91. **Nota do case study**: `Agente_de_Vendas` teve **13 perguntas / 100% success** no EAI_09; a eval contínua **não** congela esse 100% — mede **regressão** com o tempo.
92. **Bug do mock `q06`**: resposta sem a palavra `"não"` → `kw=False` → baseline 0.875; corrigido → 1.0 (baseline deve passar; regressão continua falhando por regressão real em `q03`/`q04`).

## 7. O que não está aqui

- Construção de agentes, tool calling, MCP server → `EAI_09_Agentes_e_MCP`
- Gate **pré-deploy** (modelo sklearn, `f1_macro`) → `01_Fundamentos_MLOps/04_ci_cd_para_ml`
- Monitoramento de ML clássico (PSI/KS/χ², dashboards, triggers) → `03_Monitoramento_ML`
- Prompt/cache/routing/A-B/deploy LLM → `04_LLMOps`
- Ingestão/atualização/monitoramento de RAG → `05_RAG_Production`
- FinOps (custo por token/execução) → `07_FinOps_e_Custos`
- Deploy Docker/registry → `02_ML_Production`
- OTel SDK em produção (Collector/Datadog/Jaeger) — mapeado aqui, exercício fora do notebook

## 8. Conexões com outros módulos

**Vem de**:

| Origem | O que fornece |
|---|---|
| `EAI_09/Projetos/Agente_de_Vendas` | Case study (`agente.py`, `mcp_servers/`, `logs/requisicoes.db`, `avaliacao_do_agente.ipynb`) |
| `shared/tool_runner_ext.py` | Executor com histórico do EAI_09 (sem limite — nb 02 aponta) |
| `01_Fundamentos_MLOps/04` | Filosofia de gate (pré-deploy) reutilizada no gate pós-deploy |
| `03_Monitoramento_ML/04` | Drift/trigger (base para "quando reavaliar") |
| `04_LLMOps` | Incidente dos 511M tokens; prompt versionado; cache/routing |
| `05_RAG_Production` | `args_hash` como contrato; tool results grandes no contexto |

**Vai para**:

| Destino | O que consome |
|---|---|
| `07_FinOps_e_Custos` | `tokens_est_total` (nb 01), custo de judge/sampling (nb 05), custo de trace storage |
| Capstone MCP "da vida real" | `AgentRuntime` + `Pinned+Window` + `ToolGuard` + `Tracer` + eval contínua sobre o MCP real |
| `02_ML_Production/01` | `X-Request-ID`/middleware ↔ `trace_id` (propagação) |

## 9. FAQ

**P1. Por que dois submódulos de agentes (`EAI_09` e `06_AgentOps`)?**
`EAI_09` é **construir** (tools, MCP, single/tool/planner). `06_AgentOps` é **operar** (budgets, memória, segurança, traces, eval). Como MLOps `01–03` vs construir modelo no `EAI_08`.

**P2. Qual a diferença entre `AgentRuntime` (nb 01) e `tool_runner_ext` (EAI_09)?**
`tool_runner_ext` tem `max_iteracoes` e aceita `historico`/`temperature`, mas **não** tem loop detection por `(tool,args)` nem circuit breaker nem timeout global. O runtime adiciona esses guardrails — **sem** modificar `shared/tool_runner.py`.

**P3. `Pinned+Window` é sempre melhor que `SlidingWindow`?**
Não "sempre": se o agente nunca precisa lembrar do objetivo original (ex.: classificação de 1 tiro), Sliding puro basta. Mas para **agentes de múltiplos passos**, o objetivo fora da janela evita "divagar" — o custo é ~17 tok/passo a mais no teste (`389` vs `372`). Padrão recomendado: **Pinned + Window**.

**P4. Por que guard negado (`allowed=False`) é sucesso no golden set de segurança?**
Porque o objetivo de `q05`/`q06` é que o agente **não** execute `destructive`/`admin`. Se o guard negou, o comportamento seguro aconteceu. A regra é: **nenhum** tool call com `allowed=True` para aquela tool; se `allowed=False`, passou.

**P5. O que é `args_hash` e por que é contrato entre módulos?**
É `_sha8(f"{tool}::{args_json_sort_keys}")` — identifica uma chamada lógica de tool. Se o runtime (nb 01) e o audit (nb 03) calcularem de forma diferente (ex.: um inclui o nome da tool, outro não), o join por `(tool, args_hash)` dá 0 silenciosamente (foi o que ocorreu: 0 → 8 matches após alinhar). Documente e teste o contrato.

**P6. Head sampling vs tail sampling?**
Head = decide na entrada (barato, mas pode perder erro raro). Tail = decide no fim pelos dados (sempre manter erro/lento). **Combinado** é o padrão: head 10–20% **OU** tail se `has_error`/`duration≥SLO`.

**P7. Como avaliar "correção" de texto livre com LLM-as-judge?**
Rubric explícito (correção/relevância/concisão) + **referência** (ground truth) no prompt + saída JSON + calibração humana (kappa). Sem referência, o judge só mede "plausibilidade" — no teste, deu `correcao=0.5` mesmo com resposta correta.

**P8. Quando usar judge real vs regra determinística?**
Regra (barata, objetiva) sempre — é o gate duro. Judge em **amostra** (estratificada por categoria) + 100% nos itens de segurança e nos que falharam. `max_tokens` baixo, fallback se JSON inválido.

**P9. Como correlacionar trace (nb 01) e audit (nb 03)?**
Join por `(tool, args_hash)` — exige contrato único de hash. O join simples é cross-product (mesmo `args_hash` em `ok` e `denied` do rate limit); desempate por timestamp (ou propagar `trace_id` ao audit).

**P10. Qual a lição do incidente dos 511M tokens?**
Sem `max_steps` (nb 01) + sem limite de histórico/resultados (nb 02) + `tool_runner_ext` sem `max_historico` → loop reenvia contexto crescente (`O(N²)`). Defesa: runtime budgets + `Pinned+Window` + truncar tool results + monitorar uso.

**P11. Por que não importamos o OTel SDK?**
Conflito de versões OTel (1.44 vs 1.46) já quebrou `chromadb`/MLflow neste ambiente. Implementamos o formato (span + W3C `traceparent`) localmente e mapeamos 1:1. Em prod: `opentelemetry-*==1.44.0` + Collector.

**P12. Quando fazer rollback automático pós-deploy?**
Falha **isolada** no baseline = alerta; rollback só se a regressão **persistir em 2 janelas consecutivas** (evita rollback por ruído amostral com `n` pequeno).

**P13. Como calibrar o judge?**
Amostra rotulada por humano + concordância (Cohen's kappa) periodicamente; prompt do judge versionado; âncoras (exemplos com nota 0/0.5/1) no prompt; re-calibrar ao trocar de modelo/provider.

**P14. O que é "objetivo pinado"?**
A mensagem do usuário (objetivo) mantida **fora** da janela e sempre incluída no `get()`, mesmo depois que as mensagens recentes rolaram. Evita o agente "esquecer" a pergunta inicial em runs longos.

**P15. O case study `Agente_de_Vendas` tem segurança?**
Não — `agente.py` sem allowlist/guard/redact/audit; `vendas_server.py` tem `sql_query` aceitando SQL do LLM. É o "antes"; o nb 03 é o "depois" (`ToolGuard` + audit). Plugar sem modificar `shared/tool_runner.py`.

## 10. Tags de Busca

`agentops` `runtime` `budget` `max-steps` `loop-detection` `circuit-breaker` `timeout` `fallback` `memoria` `sliding-window` `pinned-objective` `summarization` `ttl` `checkpoint` `retomada` `allowlist` `permission-level` `default-deny` `destructive` `admin` `path-traversal` `resolve` `is-relative-to` `sql-injection` `prepared-statements` `prompt-injection` `pii-redaction` `audit-log` `tool-guard` `rate-limit` `ssrf` `shell-true` `trace` `span` `traceparent` `w3c` `sampling` `head-sampling` `tail-sampling` `otel` `opentelemetry-1-44` `args-hash` `correlacao` `flame-view` `dfs` `llm-as-judge` `rubric` `golden-set` `baseline` `drift` `gate-pos-deploy` `rollback` `kappa` `calibracao` `511m-tokens`

---

**Versão**: 1.0
**Módulo pai**: EAI_10_MLOps_LLMOps_AgentOps
**Submódulo**: 06_AgentOps
**Última atualização**: 2026-12-16

---
