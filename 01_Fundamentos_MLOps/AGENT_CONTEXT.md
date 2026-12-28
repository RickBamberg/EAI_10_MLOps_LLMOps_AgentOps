# AGENT_CONTEXT — 01_Fundamentos_MLOps

## 1. Resumo Executivo

Este submódulo ensina o **ciclo operacional** de sistemas de ML/LLM: versionamento, rastreamento de experimentos (MLflow) e automação de promoção (CI/CD). É a **porta de entrada** do EAI_10 — os conceitos aqui (`hashes`, `runs`, `@champion`, `gate`) são referenciados em todos os 6 submódulos seguintes.

**Frase-âncora**: *"Modelo treinado ≠ modelo em produção."* O notebook 01 demonstra essa frase com números reais (latência, drift, serving); os notebooks 02–04 constroem as 3 ferramentas que fecham a lacuna (versionamento, MLflow, CI/CD).

**Pré-requisito real**: nenhum — este é o primeiro submódulo. Mas ele *usa* artefatos de submódulos anteriores como case study (o `Agente_de_Vendas` do EAI_09) e *produz* artefatos que os próximos vão consumir (`data/versions/`, `data/mlflow/`, `data/ci_gate_log.jsonl`).

**Números-chave validados no ambiente Windows/Python 3.11**:
- Modelo toy: `acc=1.0`, `vocab=97`, latência de serving `~2.1ms`, confiança sob drift `0.53` (vs `~0.85` in-distribution).
- A/B de prompt: `v1_incerto=0%`, `v2_incerto=60%`, concordância `40%`.
- MLflow: 4 runs, `vocab` variou `97/97/97/55` (ngram aplicado corretamente).
- Gate: `@champion` passa `6/6`; `challenger_ruim` bloqueado (`f1=0.0`, `delta=-1.0`, `0/10` no golden); `challenger_bom` promovido.

## 2. Estrutura de Arquivos

01_Fundamentos_MLOps/  
├── AGENT_CONTEXT.md ← este arquivo  
├── README.md ← pitch + como usar  
├── 01_ciclo_de_vida_ml.ipynb ← 19 células  
├── 02_versionamento.ipynb ← 20 células  
├── 03_mlflow_introducao.ipynb ← 23 células  
└── 04_ci_cd_para_ml.ipynb ← 21 células  

**Artefatos gerados (fora do submódulo, em `data/`)**:
- `data/toy_sentiment_model.joblib` — modelo do notebook 01
- `data/versions/` — estrutura caseira de versionamento do notebook 02 (dataset, modelo, prompts, manifesto)
- `data/mlflow/` — backend do MLflow (SQLite + artifacts) do notebook 03
- `data/ci_gate_log.jsonl` — audit log do gate do notebook 04

## 3. Glossário PT/EN

| PT | EN | Definição curta |
|---|---|---|
| Ciclo de vida | Lifecycle | 6 fases recorrentes: definição → dados → modelagem → empacotamento → serving → monitoramento |
| Versionamento | Versioning | 4 dimensões: código, dados, modelo, **prompt** |
| Rastreamento | Tracking | Registro de params, métricas e artefatos de cada run |
| Execução / rodada | Run | Uma execução de treino/avaliação, com `run_id` único |
| Registro de modelo | Model Registry | Catálogo de modelos versionados, com aliases |
| Alias | Alias | Nome simbólico (`@champion`, `@challenger`) apontando para uma versão |
| Portão / gate | Gate | Conjunto de testes que um challenger precisa passar antes de ser promovido |
| Campeão | Champion | O modelo que está servindo tráfego real agora |
| Desafiante | Challenger | O candidato a substituir o champion |
| Retrocesso | Rollback | Reverter o champion para uma versão anterior via troca de alias |
| Conjunto dourado | Golden set | Conjunto curado de exemplos canônicos, nunca usado em treino |
| Desvio | Drift | Mudança na distribuição dos dados de entrada ou na relação feature → target |
| Modelo serializado | Serialized model | `.joblib` ou formato `MLmodel` que persiste o objeto treinado |
| Arquivo satélite | Sidecar | `.meta.json` ao lado do binário, com metadados de reprodução |
| Depreciação | Deprecation | API sinalizada para remoção futura (ex: `artifact_path` no MLflow 3.x) |

## 4. Padrões do Submódulo

**Setup canônico de notebook** (idêntico em todos os 4):
- Localiza raiz subindo a árvore até achar `shared/`.
- `bs.setup()` + `load_dotenv()`.
- Importa `chat` e `get_provider_info` de `shared.llm_factory`.
- Imprime `Provider/Modelo/Strip` na primeira célula executável.

**Caminhos de dados** (sempre via `bs.get_data_root()`, nunca hardcoded):
- `data/` — raiz de dados do projetão.
- `data/versions/` — versionamento caseiro (notebook 02).
- `data/mlflow/` — backend MLflow (notebook 03).
- `data/ci_gate_log.jsonl` — audit log (notebook 04).

**`temperature=0.0`** em qualquer chamada de LLM que precise determinismo:
- `classificar_sentimento` (nb 01), `extrair_produto`, `gerar_resumo`, A/B de prompt (nb 02), insight (nb 01 e 03).

**`temperature=0.2`** apenas em geração de **insight** (parágrafo diagnóstico):
- Notebook 01 (célula 9), notebook 03 (célula 18). O `0.2` dá leve variação no texto, sem perder coerência.

**LLM recebe `resumo + amostra`, nunca dump**:
- Lição 3.7.8 do handoff. Se você mandar 50k linhas pro LLM, ele alucina genéricos. Notebook 01 (métricas resumidas + 5 registros) e notebook 03 (resumo estatístico + 4 runs) seguem esse padrão.

**Case study com fallback explícito**:
- Os notebooks tentam localizar `Projetos/Agente_de_Vendas/` (ou via `AGENTE_VENDAS_PATH`), e degradam para dados sintéticos com aviso visível. **Nunca quebram** se o case study estiver ausente.

**Entrega célula por célula** — markdown + python, nunca `.ipynb` em JSON.

## 5. Notebooks — Contexto Detalhado (com números reais)

### 5.1. `01_ciclo_de_vida_ml.ipynb` (19 células)

**Objetivo**: mostrar o ciclo de vida recorrente e a diferença "modelo treinado vs modelo em produção".

**O que faz**:
- Lê `logs/requisicoes.db` do `Agente_de_Vendas` (fallback sintético se ausente). Extrai `latencia_p50`, `latencia_p95`, `tools_media`, `taxa_erro`.
- Gera insight diagnóstico via LLM (uma única chamada).
- Treina `Pipeline(TfidfVectorizer, LogisticRegression)` sobre 20 reviews sintéticos.
- Serializa em `data/toy_sentiment_model.joblib` (4.4 KB).
- Serve com `serve(texto) → {label, confianca, latencia_ms}`.
- Injeta drift sintético (gírias + emojis) e mede queda de confiança.

**Números reais (execução Windows, provider DeepSeek)**:
- `Agente_de_Vendas` **não encontrado** no ambiente → fallback sintético.
- `latencia_p50=4818ms`, `p95=8870.5ms`, `tools_media=1.5`, `taxa_erro=0%`. O insight da C9 detectou "latência negativa em saudação" (bug do gerador sintético, já corrigido nos notebooks seguintes).
- Modelo: `acc_treino=1.0`, `vocab=97`, latência de serving `~2.11ms`.
- Drift: `confianca_media=0.53` (vs `~0.85` in-distribution). Pedagogia OK.

**O que o leitor aprende**: serving é contrato; confiança baixa não é bug; `joblib.load` no escopo do módulo (não por requisição).

### 5.2. `02_versionamento.ipynb` (20 células)

**Objetivo**: mostrar que "versionar código" não basta — são **4 dimensões** (código, dados, modelo, prompt).

**O que faz**:
- Cria `data/versions/{datasets,models,prompts,manifest}`.
- Registra dataset (`reviews_v1.csv`, 20 linhas, hash `f878d6dabbcf`).
- Registra modelo com sidecar `.meta.json` (`hash=c6025af889c0`, `acc_treino=1.0`, `dataset_hash=f878d6dabbcf`, `pipeline=[tfidf,clf]`, `env={python,sklearn,joblib}`).
- Extrai `SYSTEM_PROMPT` do `Agente_de_Vendas` via AST (fallback local se ausente).
- Define `PROMPT_V1` (binário forçado, 163 chars, hash `2ff23ec04bcd`) e `PROMPT_V2` (introduz `incerto`, 264 chars, hash `a1887979d643`).
- Faz A/B test com 5 inputs ambíguos, `temperature=0.0`.

**Números reais**:
- A/B: `v1_incerto=0%`, `v2_incerto=60%`, concordância `40%`, 3 divergências (todas em inputs ambíguos).
- "não é ruim não" → v1=positivo, v2=positivo (**ambos acertam** — dupla negação).
- Manifesto final: 4 entradas (dataset, modelo, prompt v1, prompt v2).

**O que o leitor aprende**: hash não é decoração; prompt é código; `temperature=0` não garante bit-a-bit entre chamadas.

### 5.3. `03_mlflow_introducao.ipynb` (23 células)

**Objetivo**: substituir o versionamento caseiro por MLflow Tracking + Registry.

**O que faz**:
- Configura MLflow local (SQLite + filesystem artifacts).
- Roda **4 runs** variando `C` e `ngram_range` (1 manual + 3 em loop).
- Compara com `mlflow.search_runs()` → DataFrame.
- Registra o melhor (`tie-break` alfabético) como `v1`, define `@champion`.
- Serve via `mlflow.sklearn.load_model("models:/name@champion")`.
- Gera insight via LLM (mesmo padrão do nb 01).

**Números reais**:
- 4 runs: `manual_c1_ng2` (t=0.43s), `manual_c0.1_ng2` (t=0.012s), `manual_c10_ng2` (t=0.009s), `manual_c1_ng1` (t=0.008s).
- `vocab`: `97/97/97/55` — **variação correta** (ngram aplicado).
- Todas com `acc=1.0` (dataset trivial, esperado).
- `@champion → v1` (tie-break).
- Serving via `@champion`: `~5-10ms` (vs `~2ms` do nb 01 — overhead de metadata).
- Insight: identificou o teto do dataset e sugeriu baseline unigrama.

**O que o leitor aprende**: `search_runs()` devolve DataFrame; `@champion` é rollback instantâneo; MLflow **não** resolve prompt/RAG/observabilidade/custo.

### 5.4. `04_ci_cd_para_ml.ipynb` (21 células)

**Objetivo**: automatizar a decisão de promover (ou bloquear) um challenger.

**O que faz**:
- Carrega `@champion` e mede em golden set (10 exemplos curados + 4 edge cases).
- Define `rodar_gate()` — **6 testes bloqueantes** (smoke, schema, golden, regressão, latência p95, determinismo) + edge cases informativos.
- Cria `challenger_ruim` (label flip total) → registra como `v2` → gate **bloqueia**.
- Cria `challenger_bom` (retreino legítimo) → registra como `v3` → gate **promove**.
- Demonstra rollback (`@champion` volta para `v1` via API).
- YAML do GitHub Actions como referência para produção.

**Números reais**:
- `@champion v1`: **6/6 ✓** + `edge_cases=4/4`, `F1_macro=1.0`, `p95=2.32ms`.
- `challenger_ruim v2`: **2 ✗** (golden `f1=0.0`, regressão `delta=-1.0`), `0/10` no golden set. **Bloqueado.**
- `@champion` **não mudou** após o bloqueio (v1).
- `challenger_bom v3`: **6/6 ✓**, `delta_f1=0.0`, `p95=7.95ms`. **Promovido.**
- Rollback `v3 → v1` funciona (predição final `positivo`).

**O que o leitor aprende**: gate é política (tolerance=0.05, golden_threshold=0.85); rollback é 1 linha de API; `@challenger` fica órfão se não deletar após promoção.

## 6. Erros Comuns / Armadilhas (todas vivenciadas)

**Armadilha #1 — `mlflow-skinny` + `mlflow` no mesmo ambiente**
- Sintoma: `ImportError: cannot import name 'IS_TRACING_SDK_ONLY' from 'mlflow.version'`.
- Causa: as duas variantes sobrescrevem arquivos em `site-packages/mlflow/`. A flag só existe no pacote **completo**.
- Fix: `pip uninstall -y mlflow-skinny`, depois `pip install --force-reinstall --no-deps "mlflow==3.18.0"`.

**Armadilha #2 — Conflito de versões OpenTelemetry**
- Sintoma: `ImportError: cannot import name '_MetricsHistogramAdvisory'` ou `ModuleNotFoundError: No module named 'opentelemetry.proto'`.
- Causa: MLflow 3.18 exige `otel-sdk>=1.37.0`; `crewai`, `azure-*` e `microsoft-opentelemetry` puxam versões incompatíveis entre si.
- Fix: alinhar `opentelemetry-api/sdk/proto/exporter` em **1.45.3** e `semantic-conventions` em **0.66b3**. Ou — recomendado — **recriar o ambiente** com `requirements.txt` enxuto.

**Armadilha #3 — `scipy 1.14` + `sklearn 1.9`**
- Sintoma: `ImportError: cannot import name '_promote' from 'scipy.spatial.transform._rotation'`.
- Causa: `sklearn 1.9` usa funcionalidade do `scipy 1.16+`.
- Fix: `pip install --upgrade "scipy>=1.16.0"`.

**Armadilha #4 — `artifact_path` posicional deprecated (MLflow 3.x)**
- Sintoma: `WARNING mlflow.models.model: artifact_path is deprecated. Please use name instead.`
- Fix: `mlflow.sklearn.log_model(modelo, name="model")` — sem `artifact_path=` como kwarg.
- **Nota**: os notebooks 03 (primeira versão) e 04 (corrigido) usam `name=`; o 03 ainda emite o warning porque o `mlflow.sklearn.log_model` interno resolve para `artifact_path` na primeira vez. Não é erro.

**Armadilha #5 — `MlflowClient._get_registered_model` não existe no MLflow 3.x**
- Sintoma: `AttributeError: 'MlflowClient' object has no attribute '_get_registered_model'`.
- Causa: método privado do MLflow 2.x, removido no 3.x.
- Fix: `client.get_registered_model(MODEL_NAME)` — API pública, retorna `RegisteredModel`.

**Armadilha #6 — `rm.aliases` é `{alias_name: version_str}`, não o inverso**
- Sintoma: `print` mostra `@c, @h, @a, @m, @p, @i, @o, @n` (iteração sobre caracteres).
- Causa: dict comprehension ingênuo `{v: a for a, v in rm.aliases.items()}` sobrescreve com o **último** alias; ao listar, você itera a string.
- Fix: `aliases_por_versao.setdefault(str(version_str), []).append(alias_name)` — acumula aliases múltiplos por versão.

**Armadilha #7 — `@challenger` órfão após promoção**
- Sintoma: Registry mostra `v3 → @champion` e `@challenger → v3` simultaneamente (confuso).
- Fix: `client.delete_registered_model_alias(MODEL_NAME, "challenger")` após a promoção.

**Armadilha #8 — `latencia_ms` negativa no log sintético**
- Sintoma: `saudação` com `latencia_ms = -35`.
- Causa: `random.randint(-500, 800)` somado a `400` dá mínimo `-100` sem clamp.
- Fix: `max(0, base + random.randint(...))`. Bug já corrigido no fallback dos próximos notebooks.
- **Curiosidade pedagógica**: o insight do LLM na C9 do nb 01 **detectou** o valor negativo sozinho — validação prática do exercício.

**Armadilha #9 — `data/mlflow/` cresce silenciosamente**
- Cada re-run do notebook 03/04 acumula artefatos. Se você re-executar 5×, tem 5 cópias do `.joblib`. Localmente, delete a pasta para recomeçar.
- Em produção: artifact store em S3/GCS com retenção.

**Armadilha #10 — Golden set não pode vir do treino**
- Se o golden set for derivado de `X_train`, o gate é teatro — o modelo acerta porque já viu.
- Neste submódulo, o golden set é **curado à mão** e nunca entra em `.fit()`.

**Armadilha #11 — `temperature=0` não é determinístico entre chamadas**
- No A/B do nb 02, uma rodada de cada prompt. Para robustez, seria 3-5 rodadas e comparar distribuições. Mesmo `temperature=0.0` pode variar por causa de sampling residual do backend.

**Armadilha #12 — `search_runs()` devolve colunas com prefixo**
- `params.C`, `metrics.acc_treino`, `tags.mlflow.runName`. Esquecer o prefixo gera `KeyError`.

## 7. O que não está aqui

- **FastAPI, Docker, model serving em produção** → `02_ML_Production/`
- **Drift formal (PSI, KS, Evidently), dashboards, triggers de retraining** → `03_Monitoramento_ML/`
- **Versionamento de prompt com golden set, cache semântico, A/B contínuo, roteamento** → `04_LLMOps/`
- **RAG em produção, ingestão contínua, escalabilidade vetorial** → `05_RAG_Production/`
- **Observabilidade de agente, traces, memória, permissões, evals contínuas** → `06_AgentOps/`
- **Custo por token, cost-per-useful-agent, otimização** → `07_FinOps_e_Custos/`
- **Deploy real de MLflow server em produção (Postgres/S3)** → coberto em `02_ML_Production/04_model_registry`

## 8. Conexões com outros módulos

**Vem de**:

| Origem | O que fornece |
|---|---|
| EAI_07 (Fundamentos LLM) | `chat()`, `temperature`, filtro `<ds_safety>` |
| EAI_08 (AI Engineering) | Padrão de `shared/` (setup, imports) |
| EAI_09 (Agentes e MCP) | `Agente_de_Vendas/` como case study (logs, prompt, tools) |

**Vai para**:

| Destino | O que consome |
|---|---|
| `02_ML_Production/01_api_com_fastapi` | O contrato `serve(texto) → dict` (nb 01) vira endpoint |
| `02_ML_Production/04_model_registry` | Expande o registry do nb 03 para produção |
| `03_Monitoramento_ML/01_drift_detection` | O drift sintético do nb 01 vira detector formal |
| `03_Monitoramento_ML/04_retraining_triggers` | O gate do nb 04 vira trigger contínuo |
| `04_LLMOps/01_versionamento_de_prompts` | Expande o versionamento de prompt do nb 02 |
| `04_LLMOps/04_ab_testing_llm` | O A/B do nb 02 vira A/B estatístico com golden set |
| `06_AgentOps/05_avaliacao_continua` | O gate do nb 04 vira eval contínua (com LLM-juiz) |
| `07_FinOps_e_Custos` | `iteracoes × tokens × preço` vira métrica de custo |

**Como usar `Agente_de_Vendas` como case study** (mapeamento):

| Submódulo | Como usar |
|---|---|
| `01_Fundamentos_MLOps` | `logs/requisicoes.db` como exemplo de ciclo de vida |
| `02_ML_Production` | `app.py`/`api.py` como exemplo de deploy; `mcp_servers/` como empacotamento |
| `03_Monitoramento` | latências + `tools_usadas` como métricas de drift |
| `04_LLMOps` | `SYSTEM_PROMPT` versionado; A/B com `temperature=0` vs `0.3` |
| `06_AgentOps` | `resultado['historico']` como trace de execução; `avaliacao_do_agente.ipynb` como base de evals |
| `07_FinOps` | `iteracoes × tokens` → custo por pergunta |

## 9. FAQ

**P1. Por que 4 dimensões de versionamento? Não é só código + modelo?**
Porque **dados** e **prompt** mudam o comportamento do sistema sem alterar código nem pesos. Se você versiona só 2, quando o comportamento degrada, não há como saber *qual* dimensão mudou. É caça às bruxas.

**P2. Por que `temperature=0.0` no A/B, se mesmo assim não é 100% determinístico?**
Porque reduz variabilidade *o suficiente* para a comparação qualitativa ser válida. A lição do nb 02 é que uma rodada de cada **basta** para ver divergência estrutural (incerto vs binário) — não para medir significância estatística. Significância fica em `04_LLMOps/04_ab_testing_llm`.

**P3. Preciso de `mlflow-skinny` também?**
Não. O `mlflow` completo inclui o `skinny`. Instalar as duas variantes no mesmo ambiente quebra o import. Use só `mlflow`.

**P4. Por que `data/versions/` e `data/mlflow/` coexistem? Não é redundante?**
`versions/` é o **contrato legível por humano** (JSON + CSV + `.md` de prompt). `mlflow.db` é o **índice legível por máquina** (SQLite, com runs e aliases). O nb 03 referencia `versions/` como `param` do MLflow — os dois se complementam, não competem.

**P5. Por que `search_runs()` devolve DataFrame, mas `get_model_version_by_alias()` devolve objeto?**
`search_runs` é para **explorar** (muitas runs, comparar). `get_model_version_by_alias` é para **resolver** (um modelo, uma versão). APIs diferentes para necessidades diferentes.

**P6. O gate do nb 04 é um teste ou um deploy?**
Só um teste. O deploy fica em `02_ML_Production` (FastAPI + Docker). O gate só decide se o `@champion` **pode** ser promovido — o serving recarrega no próximo request (ou em TTL).

**P7. Se o challenger falha no golden set, é descartado?**
Não. Fica registrado no Registry (sem alias ou com `@archived`). Você pode querer investigar, ajustar, ou usar como baseline negativo.

**P8. Por que `p95 < 50ms` e não `p99`?**
`p95` captura a cauda "realista" (5% dos usuários sentem). `p99` captura só 1% e é muito sensível a outliers de medição em ambiente controlado. Em produção, `p99` é relevante com volume alto (`> 10k req/min`) — aí sim migra para `p99`.

**P9. Por que o modelo toy tem `acc=1.0` e `vocab=97`? Não é overfitting?**
Sim, é overfitting **proposital**. O dataset tem 20 exemplos triviais. O ponto não é qualidade do modelo — é o **ciclo operacional** (serialização, serving, drift). Em projeto real, o dataset é maior e `acc<1.0` é normal.

**P10. O `Agente_de_Vendas` é obrigatório como case study?**
Não. O notebook 01 degrada para log sintético se não encontrar. Mas você **perde** a lição mais valiosa: ver números reais de produção e aprender a lê-los. Se não estiver presente, defina `AGENTE_VENDAS_PATH` ou ajuste `_find_agente_de_vendas`.

**P11. Por que `data/mlflow/` não deve ir para o git?**
Porque o `.db` + `artifacts/` são regeneráveis (via re-execução do notebook). Commitar duplica binário e quebra a invariante "artefato imutável" — o `.db` tem `run_id`s que mudam a cada re-run.

**P12. A armadilha do `latencia_ms=-35` afeta a pedagogia?**
Não — e o LLM a detectou sozinho. É evidência de que "resumo + amostra" funciona. Já corrigida nos próximos notebooks.

**P13. Preciso de Docker para rodar este submódulo?**
Não. Todo o submódulo é Jupyter + MLflow local (SQLite). Docker entra em `02_ML_Production`.

**P14. Se eu rodar o notebook 04 de novo, o Registry acumula versões?**
Sim — `v4, v5, v6...`. MLflow **nunca sobrescreve**. Para recomeçar: delete `data/mlflow/` e rode o 03 do zero. Os notebooks 03 e 04 são idempotentes por design, mas não resets.

## 10. Tags de Busca

`ciclo-de-vida` `mlops` `llmops` `mlflow` `tracking` `registry` `alias` `champion` `challenger` `gate` `ci-cd` `versionamento` `hash` `sidecar` `golden-set` `drift` `latencia` `p95` `model-serving` `joblib` `sklearn` `tfidf` `logistic-regression` `sqlite` `a-b-test` `prompt` `determinismo` `rollback` `retraining` `artifact-store` `github-actions` `audit-log`

---

**Versão**: 1.0
**Módulo pai**: EAI_10_MLOps_LLMOps_AgentOps
**Submódulo**: 01_Fundamentos_MLOps
**Última atualização**: 2026-12-08

---