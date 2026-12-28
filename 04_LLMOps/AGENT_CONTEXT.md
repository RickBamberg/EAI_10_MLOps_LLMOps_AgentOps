# AGENT_CONTEXT — 04_LLMOps

## 1. Resumo Executivo

Este submódulo cobre o ciclo de vida de **aplicações LLM**: versionamento de prompts, cache semântico, roteamento entre modelos/prompts, A/B testing estatístico e deploy da aplicação integrando os quatro. É a ponte entre MLOps clássico (`01–03`) e operação de LLM/agentes (`06–07`).

**Frase-âncora**: *Prompt é código de produção.* Muda comportamento, é editado com frequência, precisa de versão, teste, rollback e métrica — e o deploy precisa tratar `incerto` como saída de primeira classe (abstenção), não como erro.

**Números-chave validados (Windows 11 / Python 3.11 / DeepSeek `deepseek-chat`)**:
- A/B inicial (nb 01): `v1` acc 100% (cobertura 100%), `v2` 98,33% (1 `incerto`), `v3` 100%. Latência média ~876–948 ms.
- Cache (nb 02): hit rate 98,33% (t=0,65) → 35% (t=0,92); `hit_correctness` 100% no dataset trivial — risco de falso hit só apareceu com teste adversarial (`não recomendo` vs `recomendo`, sim ~0,90–0,934).
- Roteamento (nb 03): `sempre_barato` 45 tokens; `roteado` 47,4 tokens (2,9% caros com t=0,5); `sempre_caro` 125 tokens. Cache+routing → 84,4% de economia (15,6% custo relativo).
- A/B estatístico (nb 04): n=30 (22 easy + 8 adversarial); v1 100% vs v3 86,67%; n01=0, n10=4; McNemar p=0,125; CI bootstrap [-26,67%, -3,33%]. **v3 acc_validos=100%, taxa_abstencao=13,33%** — os 4 "erros" eram `incerto` em adversariais.
- Deploy (nb 05): 7 endpoints; roteamento corrigido por confiança (`conf < 0,7 → caro`); `/prompt/switch` rollback; `/review/queue` n=4; chamadas reais v3 → `incerto` e `positivo`.

## 2. Estrutura de Arquivos

04_LLMOps/   
├── AGENT_CONTEXT.md   
├── README.md   
├── 01_versionamento_de_prompts.ipynb   
├── 02_caching_semantico.ipynb   
├── 03_roteamento_em_producao.ipynb   
├── 04_ab_testing_llm.ipynb   
└── 05_deploy_llm_app.ipynb   

**Artefatos gerados (em `data/`)**:
- `data/prompts/{v1,v2,v3}/system.md + meta.json`, `data/prompts/active.json`
- Logs/artefatos de A/B e métricas em MLflow (opcional, nb 01/04)
- `data/mlflow/mlflow.db` (modelo `@champion` usado no roteamento)

## 3. Glossário PT/EN

| PT | EN | Definição curta |
|---|---|---|
| Prompt versionado | Prompt versioning | Prompt como artefato versionado (`system.md` + hash + changelog) |
| Cache semântico | Semantic cache | Reutiliza resposta por similaridade (não só hash exato) |
| Limiar / threshold | Threshold | Corte de similaridade (cache) ou complexidade/confiança (roteamento) |
| Falso hit | False hit | Hit de cache com resposta semanticamente errada |
| Roteamento | Routing | Escolher prompt/modelo por query (barato vs caro) |
| Abstenção | Abstention | Saída `incerto` em vez de forçar binário |
| Taxa de abstenção | Abstention rate | % de `incerto` no total |
| Acurácia válida | Valid accuracy | Acurácia só nas respostas definitivas (`acc_validos`) |
| Teste de McNemar | McNemar test | Teste pareado para binário (foco nos discordantes) |
| Bootstrap CI | Bootstrap CI | IC sem assumir normalidade (reamostragem) |
| Inflação de paráfrase | Paraphrase inflation | `n` nominal parece maior que o `n` efetivo independente |
| Review queue | Review queue | Fila de `incerto` para revisão humana / feedback loop |

## 4. Padrões do Submódulo

- Setup canônico `shared.bootstrap` + `load_dotenv`.
- **`PromptRegistry`** em `data/prompts/` com `register`, `get`, `set_active`, `active`; versões com `hash` SHA-256 truncado e `changelog`.
- **Cache key = `(prompt_hash, texto)`** (e idealmente `allow_abstention`/`model_version`). Mudança de prompt invalida o cache.
- **`temperature=0.0`** em A/B e classificação; **sleep/backoff** em chamadas em loop (rate limit).
- **Amostra estratificada** (easy + adversarial), nunca só aleatória do golden set trivial.
- **Saída `incerto` é válida**; `acc_validos` e `taxa_abstencao` devem ser reportadas junto com accuracy bruta.
- **`load_dotenv(..., override=True)`** ou reiniciar kernel após alterar `.env` (evita variável do Windows sobrepor).

## 5. Notebooks — Contexto Detalhado (números reais)

### 5.1 `01_versionamento_de_prompts.ipynb`
- 3 versões: v1 (163 chars, `2ff23ec04bcd`), v2 (264, `a1887979d643`), v3 (470, `6069eca78e4a`, few-shot).
- Golden set: 60 amostras (20 originais × 3 variantes: original/prefixo/sufixo).
- Resultado: v1 100%/100%, v2 98,33%/98% (1 `incerto`), v3 100%/100%; `acc_validos=100%` em todas.
- Lição: dataset fácil satura; A/B não distingue v1 de v3. Rollback via `set_active` é <1 ms.

### 5.2 `02_caching_semantico.ipynb`
- `SemanticCache` com TF-IDF char n-grams (3–5); `ExactCache` como baseline.
- Sweep: t=0,65 hit 98,33%; t=0,75 96,67%; t=0,85 73,33%; t=0,92 35,00% (latência média 16 / 31 / 240,7 / 585,4 ms vs 900 ms sem cache).
- Invalidação por `prompt_hash`: rollback v3→v1 gera MISS; volta v3 → HIT.
- **Teste adversarial de falso hit**: cache só de positivos; queries negativas `não recomendo a todos` (sim 0,916), `não adorei o produto` (0,898), `não é excelente qualidade` (**0,934** — falso hit até em t=0,92). TF-IDF falha em negação; produção exige embeddings semânticos.
- Env: `prometheus_client` opcional não usado aqui.

### 5.3 `03_roteamento_em_producao.ipynb`
- 68 amostras (60 golden + 8 adversariais).
- Estratégias: `sempre_barato` 45 tokens/950 ms; `roteado` 47,4 tokens/954 ms (2,9% caros); `sempre_caro` 125 tokens/1086 ms.
- Sweep threshold (complexidade média): 0,3 → 20,6% caros; 0,5 → 2,9%; 0,6/0,7 → 0%.
- Cache+routing: baseline 125 tokens; sem cache com rot 65 (52%); cache sem rot 37,5 (30%); cache+rot 19,5 (**15,6%**, economia 84,4%).
- Problemas reais: (a) roteamento por complexidade `score>=0.5` nunca disparava (score ~0,15–0,44); (b) A/B real falhou por rate limit (20 chamadas rápidas) e `except Exception` escondeu o erro. Lição: rotear por `confianca_v1 < 0,7` e logar exceção.
- Reexecução com 5 amostras e sleep 2s: v1=v3=100% (amostra sem adversariais — sample aleatório falha em cobrir).

### 5.4 `04_ab_testing_llm.ipynb`
- Sample size McNemar (α=.05, power=.80): 10% → 155; 15% → 85; 35% → 27. Escolhido n=30 (22 easy + 8 adv).
- Resultado: v1 100%, v3 86,67%, delta -13,33%; n01=0, n10=4; McNemar p=0,125 (não significativo); bootstrap CI [-26,67%, -3,33%] (otimista por paráfrases).
- Diagnóstico: 4 erros de v3 são **todos `incerto`** em adversariais; `acc_validos=100%`, `taxa_abstencao=13,33%`. Em `v3_validos`, n01=n10=0 (concordância total).
- ROI (100k req/dia, R$0,10/erro) ficou negativo com delta -13,33%.
- Lição: output spaces diferentes (binário vs incerto) invalidam comparação direta de accuracy; reportar `acc_validos` + `taxa_abstencao`; CI vs McNemar podem discordar com n pequeno; paraphrase inflation (n efetivo ~15, não 30).

### 5.5 `05_deploy_llm_app.ipynb`
- `build_app()` factory, lifespan, middleware `X-Request-ID`/`X-Elapsed-Ms`.
- Endpoints: `/health`, `/classify`, `/cache/stats`, `/prompt/active`, `/prompt/switch`, `/review/queue`, `/metrics`.
- Roteamento corrigido: `_decidir_rota(texto, confianca_v1, threshold_conf=0.7)` → se `conf<0.7` ou `oov>0.5` vai para v3 (`caro`); senão v1 (`barato`).
- Header `X-Allow-Abstention` (default true): false força v1 binário; true permite v3 com `incerto`.
- Testes: ambíguo → `incerto` v3 caro; `allow=false` → binário v1 barato (cache MISS por prompt_hash diferente); `/prompt/switch` v3→v1→v3; `/review/queue` 4 itens; `/metrics` `llm_review_queue_size 4.0`.
- Chamadas reais (com chave válida): `"achei bom mas..."` → `incerto`; `"adorei o produto..."` → `positivo`.

## 6. Erros Comuns / Armadilhas (todas vivenciadas)

1. **Golden set trivial satura**: v1=v2=v3=100% → A/B não distingue. Ampliar com adversariais (negação, misto, ambíguo, idioma misto).
2. **A/B com output spaces diferentes é inválido**: v1 binário vs v3 ternário faz `incerto` contar como erro. Reportar `acc_validos` + `taxa_abstencao`; ou testar no mesmo espaço.
3. **Falso hit de cache escondido por augmentação que preserva label**: prefixo/sufixo mantêm rótulo → `hit_correctness=100%`. Testar cache de uma classe contra queries opostas.
4. **TF-IDF char n-grams falha em negação**: `não é excelente qualidade` tem sim 0,934 (falso hit até em t=0,92). Em produção usar embeddings semânticos (sentence-transformers/OpenAI).
5. **Cache key sem `prompt_hash`**: mudança de prompt retorna resposta antiga. Incluir `prompt_hash` (e `allow_abstention`/`model_version`).
6. **Roteamento por score médio com threshold alto**: `score>=0.5` nunca dispara (scores ~0,15–0,44). Usar `confianca_v1 < 0,7` (ou calibrar com dados).
7. **`except Exception: return "ERROR"` esconde a causa**: `APIStatusError`, `AuthenticationError`, `429`, timeout viram todos "ERROR". Logar tipo + status/mensagem.
8. **Rate limit em loop apertado**: 20 chamadas rápidas → 429; usar `sleep`/backoff exponencial e `max_retries` limitado. No A/B usar sleeps (1,5–2 s) ou batches.
9. **Variável de ambiente do Windows sobrescreve `.env`**: `load_dotenv()` padrão não sobrescreve `os.environ`. Sintoma: `AuthenticationError` mesmo com chave correta no `.env`. Fix: `load_dotenv(..., override=True)` ou remover a variável do SO e reiniciar kernel.
10. **Sample aleatório de golden set não inclui adversariais**: 5 amostras sorteadas → 0 adversariais → v1=v3=100%. Estratificar (`22 easy + 8 adv`).
11. **McNemar underpowered vs bootstrap otimista**: n_discordant=4 → p=0,125; bootstrap trata 30 como independentes, mas 22 são paráfrases (n efetivo ~15). Reportar `n_discordant` e evitar excesso de paráfrases.
12. **A/B sem sample size definido antes = p-hacking**: fixar n antes de olhar dados; multiple comparisons com Bonferroni quando testar >1 par.
13. **`prompt_switch` sem auth/audit**: em produção exigir autenticação e log de mudança (quem, quando, de/para).
14. **Review queue em memória e sem dedup**: em produção usar SQL/Redis com `UNIQUE(texto_hash)` e processo de revisão com SLA/dono; senão `incerto` vira só log.
15. **Loop com histórico/tool results gigantes**: sintoma de consumo explosivo (ex.: 3.186 requests / 511M tokens / $14,44 em um dia). Truncar histórico e resultados de tools no agente (`tool_runner_ext`) e monitorar uso diário.

## 7. O que não está aqui

- Ingestão contínua / monitoramento de retrieval → `05_RAG_Production`
- Runtime de agente, memória, permissões, traces, evals contínuas → `06_AgentOps`
- Custo por token e otimização fina → `07_FinOps_e_Custos`
- Deploy em Docker/registry → `02_ML_Production` (este nb 05 usa TestClient/local)

## 8. Conexões com outros módulos

**Vem de**: `01_Fundamentos_MLOps` (versionamento, MLflow), `02_ML_Production` (padrão FastAPI/testclient/middleware), `03_Monitoramento_ML` (thresholds, health, alertas).
**Vai para**: `05_RAG_Production` (cache/monitoramento de retrieval), `06_AgentOps` (runtime de agente, traces, evals), `07_FinOps_e_Custos` (ROI de cache/routing, custo por token).

**Agente_de_Vendas como case study**: `SYSTEM_PROMPT` versionado e `logs/requisicoes.db` como fonte de métricas; cuidado com histórico inflado em `tool_runner_ext`.

## 9. FAQ

**P1. Por que o v3 “perdeu” no A/B?** Não perdeu: 4 erros eram `incerto` em adversariais. `acc_validos=100%`, abstenção 13,3%. É trade-off (honestidade vs cobertura).
**P2. Quando usar v1 vs v3?** v1 para resposta obrigatória/binária (SLA); v3 para pipeline com revisão humana/abstenção; `X-Allow-Abstention` controla por cliente.
**P3. Cache semântico precisa de embeddings?** Sim em produção (negação/sinônimos). TF-IDF char n-gram serve para demo, falha em negação.
**P4. Qual threshold de cache?** Depende do domínio e embedding; calibrar em adversarial; 0,85 é conservador; 0,92 só quase-exato.
**P5. Como rotear?** Comece por `confianca_v1 < 0,7` (+ OOV); calibre com sweep em dataset adversarial; combine cache primeiro, routing depois.
**P6. Quantas amostras no A/B?** McNemar: ~27 para efeito forte, ~155 para efeito fraco; sempre estratificar adversariais; reportar `n_discordant`.
**P7. Por que `AuthenticationError` com chave certa?** Variável do Windows antiga sobrescrevendo `.env`; `load_dotenv(override=True)` ou remover a var do SO/reiniciar kernel.
**P8. Como evitar o gasto de 511M tokens?** Não deixar loop de agente sem truncar histórico; limitar `max_iteracoes`; monitorar uso; usar `max_tokens` baixo em classificação; sleeps/backoff.

## 10. Tags de Busca

`llmops` `prompt-versioning` `prompt-registry` `semantic-cache` `tfidf-char` `negation` `false-hit` `routing` `confidence-routing` `ab-testing` `mcnemar` `bootstrap` `abstention` `incerto` `review-queue` `fastapi` `prompt-switch` `rate-limit` `authentication-error` `dotenv-override` `paraphrase-inflation` `bonferroni` `roi`

---

**Versão**: 1.0
**Módulo pai**: EAI_10_MLOps_LLMOps_AgentOps
**Submódulo**: 04_LLMOps
**Última atualização**: 2026-12-14

---