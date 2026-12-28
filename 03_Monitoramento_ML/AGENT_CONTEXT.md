# AGENT_CONTEXT — 03_Monitoramento_ML

## 1. Resumo Executivo

Este submódulo ensina o **lado pós-deploy** do ciclo de ML: como saber se o modelo em produção está degradando, e **o que fazer** quando está. Cobre as 3 camadas do monitoramento — **detecção** (PSI/KS/χ²), **visualização** (dashboards, alertas), e **ação** (retraining, rollback, canary).

**Frase-âncora**: *"Modelo bom no dia 1 pode ser ruim no dia 30 — sem ninguém fazer deploy."* O `01_Fundamentos` mostrou o problema (drift sintético); o `02_ML_Production` mostrou como servir; este submódulo mostra como **não deixar o modelo apodrecer** em produção.

**Pré-requisito real**: `01_Fundamentos_MLOps` + `02_ML_Production` completos. O `@champion` do 01/04 é o modelo monitorado aqui.

**Números-chave validados (Windows 11, Python 3.11)**:
- Detector: `stable → 0.014`, `mild → PSI 0.32` (**2× o threshold crítico**), `extreme → PSI 12.04`.
- Decomposição: `mild` teve **71% do PSI** em **1 único bin** (`0.43-0.57`, centro da distribuição).
- Calibração: `p95(bons) = 0.166`, `p5(ruins) = 1.093` — separação **limpa** entre "bom" e "ruim".
- Threshold canônico `0.10`: **32% de falsos positivos** neste domínio.
- Janela deslizante: `sem 12 vs treino = 3.42` (critical), `sem 12 vs sem 11 = 0.109` (warning).
- Health score: `93.7 → 11.0` em 30 dias sintéticos.
- Retraining: `challenger = 1.0` em golden/novo/antigo (dataset trivial), shadow `100%` de concordância, canary `PASSOU`.

## 2. Estrutura de Arquivos
# AGENT_CONTEXT — 03_Monitoramento_ML

## 1. Resumo Executivo

Este submódulo ensina o **lado pós-deploy** do ciclo de ML: como saber se o modelo em produção está degradando, e **o que fazer** quando está. Cobre as 3 camadas do monitoramento — **detecção** (PSI/KS/χ²), **visualização** (dashboards, alertas), e **ação** (retraining, rollback, canary).

**Frase-âncora**: *"Modelo bom no dia 1 pode ser ruim no dia 30 — sem ninguém fazer deploy."* O `01_Fundamentos` mostrou o problema (drift sintético); o `02_ML_Production` mostrou como servir; este submódulo mostra como **não deixar o modelo apodrecer** em produção.

**Pré-requisito real**: `01_Fundamentos_MLOps` + `02_ML_Production` completos. O `@champion` do 01/04 é o modelo monitorado aqui.

**Números-chave validados (Windows 11, Python 3.11)**:
- Detector: `stable → 0.014`, `mild → PSI 0.32` (**2× o threshold crítico**), `extreme → PSI 12.04`.
- Decomposição: `mild` teve **71% do PSI** em **1 único bin** (`0.43-0.57`, centro da distribuição).
- Calibração: `p95(bons) = 0.166`, `p5(ruins) = 1.093` — separação **limpa** entre "bom" e "ruim".
- Threshold canônico `0.10`: **32% de falsos positivos** neste domínio.
- Janela deslizante: `sem 12 vs treino = 3.42` (critical), `sem 12 vs sem 11 = 0.109` (warning).
- Health score: `93.7 → 11.0` em 30 dias sintéticos.
- Retraining: `challenger = 1.0` em golden/novo/antigo (dataset trivial), shadow `100%` de concordância, canary `PASSOU`.

## 2. Estrutura de Arquivos

```text
03_Monitoramento_ML/
├── AGENT_CONTEXT.md ← este arquivo
├── README.md ← pitch + como usar
├── 01_drift_detection.ipynb ← 20 células
├── 02_psi_e_metricas.ipynb ← 20 células
├── 03_dashboards_de_monitoramento.ipynb ← 21 células
└── 04_retraining_triggers.ipynb ← 21 células
```

**Artefatos gerados (em `data/`)**:
- `data/drift_alerts.jsonl` — alertas do nb 01 (consumido pelo nb 03)
- `data/drift_metrics.jsonl` — métricas do nb 02 (consumido pelo nb 03)
- `data/dashboard_metrics.jsonl` — série temporal do nb 03
- `data/alertmanager_rules.yaml` — regras Prometheus (nb 03)
- `data/grafana_dashboard.json` — dashboard importável (nb 03)
- `data/challenger.joblib` — modelo retreinado (nb 04)

## 3. Glossário PT/EN

| PT | EN | Definição curta |
|---|---|---|
| Drift de dados | Data drift | Distribuição de X muda (input) |
| Drift de conceito | Concept drift | Relação X → y muda (o "significado" muda) |
| Drift de rótulo | Label drift | Distribuição de y muda (prior shift) |
| PSI | Population Stability Index | Divergência entre distribuições via bins (simétrica) |
| KS | Kolmogorov-Smirnov | Distância máxima entre CDFs (2 amostras) |
| χ² | Chi-square | Diferença de frequências categóricas |
| JS | Jensen-Shannon | Divergência simétrica e bounded (alternativa ao PSI) |
| KL | Kullback-Leibler | Divergência não-simétrica (info theory) |
| Referência | Reference | Distribuição de comparação (treino ou janela) |
| Janela deslizante | Sliding window | Referência móvel (últimos N dias) |
| Health score | Health score | Agregação de 5 sinais em `0-100` |
| Alerta | Alert | Sinal disparado por threshold + `for:` |
| Burn-rate | Burn-rate | Taxa de consumo de erro (SLO, mais sofisticado) |
| Shadow mode | Shadow mode | Modelo em paralelo sem servir tráfego |
| Canary | Canary | Promoção gradual (10% → 100%) |
| Rollback | Rollback | Reverter `@champion` via alias (minutos) |
| Catastrophic forgetting | Catastrophic forgetting | Modelo esquece padrões antigos ao treinar só com novos |
| ROI | ROI | Retorno sobre investimento (benefício vs custo) |

## 4. Padrões do Submódulo

**Setup canônico** (idêntico em todos os 4):
- Localiza raiz subindo a árvore até achar `shared/`.
- `bs.setup()` + `load_dotenv()`.
- Importa `chat` e `get_provider_info`.
- Imprime `Provider/Modelo/Strip`.

**Carregamento do modelo** (fallback em cascata):
1. MLflow `@champion` (se `data/mlflow/mlflow.db` existe).
2. `toy_sentiment_model.joblib` (local).
3. Treino fresh (sempre funciona).

**Detector reutilizável**:
- `DriftDetector` (nb 01) com `detectar_psi`, `detectar_ks`, `detectar_chi2`.
- Funções `psi()`, `js_divergence()`, `kl_divergence()` (nb 02) — standalone para experimentação.

**Thresholds e convenções**:
- PSI: `0.10` (warning), `0.25` (critical) — canônico Basel, **calibrável**.
- KS: `p < 0.05` **e** `D > 0.10` (evita detectar "irrelevante com n grande").
- χ²: `p < 0.05` (só categórico com `E_i ≥ 5`).

**`temperature=0.2`** para insight LLM (não há determinismo estrito necessário).

**LLM recebe `resumo + amostra`**: nb 01 (resumo de alertas + score PSI), nb 02 (resumo de métricas + amostra), nb 03 (resumo de health + série), nb 04 (resumo de f1 + ações).

## 5. Notebooks — Contexto Detalhado (com números reais)

### 5.1. `01_drift_detection.ipynb` (20 células)

**Objetivo**: formalizar o drift sintético do Fundamentos (nb 01) em detector com 3 métricas.

**O que faz**:
- Carrega `toy_sentiment_model.joblib`.
- Gera 4 batches (200 textos cada): `stable`, `mild`, `severe`, `extreme`.
- Define `DriftDetector` com PSI, KS, χ².
- Extrai 4 features por batch: `score`, `length`, `oov_rate`, `predicted_label`.
- Roda detector em 4 features × 4 batches × 2 métricas = **32 linhas de resultado**.
- Agrega em **alerta único** (`STABLE`/`WARNING`/`CRITICAL`) com regra de decisão.
- Drift operacional: latência + tipo de requisição (fallback sintético se `Agente_de_Vendas` ausente).
- Salva `data/drift_alerts.jsonl` (consumido pelo nb 03).

**Números reais**:
- `stable → ✓ STABLE` (score PSI=0.014, KS=0.04)
- `mild → ✗ CRITICAL` (**PSI=0.325** ≥ 0.25, **KS=0.108 stable**)
- `severe → ✗ CRITICAL` (PSI=0.942, KS=0.230)
- `extreme → ✗ CRITICAL` (PSI=**12.04**, KS=**0.48**)
- **Descoberta pedagógica**: `mild` deu `CRITICAL` (não `WARNING`) — porque 30% de drift no pool já é massa suficiente para PSI > 0.25. **PSI vê massa, KS vê forma**.
- `label drift` no `extreme`: `PSI=0.08 (stable)` mas `χ²=10.8 (critical)` — **χ² detecta primeiro em categórico com poucas categorias**.

**O que o leitor aprende**: PSI e KS discordam (por isso os dois), `mild` pode ser `CRITICAL` antes de `WARNING`, `label drift` requer χ², drift operacional é medível.

### 5.2. `02_psi_e_metricas.ipynb` (20 células)

**Objetivo**: aprofundar PSI e comparar com alternativas (JS, KL).

**O que faz**:
- **Decompõe** o PSI do `mild` em **contribuição por bin** (10 bins).
- Testa **4 configurações de binning** (`deciles`, `quartis`, `equal_width`, `few_bins`).
- Compara **PSI vs JS vs √JS vs KL**.
- **Calibração empírica**: 25 batches "bons" vs 25 "ruins".
- **Janela deslizante**: 12 semanas, PSI vs treino (fixo) vs janela (móvel).
- Simula **job de drift em serving** (buffer + cálculo periódico).

**Números reais**:
- Decomposição `mild`: **71% do PSI em 1 único bin** (`0.434-0.572`, contribuição `0.2314` de `0.3248` total).
- Bins mudam status:
  - `deciles`: `mild=0.325 (critical)`
  - `quartis`: `mild=0.087 (stable)`
  - `equal_width`: `mild=**1.870**` (**explode** por causa de bins vazios)
- **Calibração**:
  - `p95(bons) = 0.166`, `p5(ruins) = 1.093` — separação **limpa**.
  - **Falsos positivos** com threshold `0.10` canônico: **8/25 (32%)**.
  - **Falsos negativos** com threshold `0.25` canônico: **0/25**.
- **Janela deslizante**: `sem 12 vs treino = 3.420 (critical)`, `sem 12 vs sem 11 = 0.109 (warning)` — **31× de diferença**.

**Descoberta**: `threshold_crit = mean − 2σ = -1.72` (**negativo**, inválido) — `2σ` não funciona com cauda longa (PSI de `extreme=12` puxa a média). **Fix**: usar quantis (`p95` de bons, `p5` de ruins).

**O que o leitor aprende**: PSI é dominado por 1 bin, bins mudam status, calibração é obrigatória, `mean ± 2σ` falha com caudas longas, janela deslizante detecta "explosão" (não "acúmulo").

### 5.3. `03_dashboards_de_monitoramento.ipynb` (21 células)

**Objetivo**: transformar números em sinal visual (health score, série temporal, Prometheus, Grafana).

**O que faz**:
- `calcular_health()` — agrega 5 sinais (`psi`, `ks`, `lat`, `erro`, `alerta`) em `0-100`.
- Testa 6 cenários (`tudo OK` → `catástrofe`).
- Gera **série temporal sintética** de 30 dias (3 fases: estável, degradando, crítico).
- Plota **dashboard local** com 4 subplots (matplotlib).
- Salva `dashboard_metrics.jsonl` (30 registros, 11 campos).
- Expõe **`/metrics` Prometheus** (via `prometheus_client`).
- Gera **`alertmanager_rules.yaml`** (5 regras).
- Gera **`grafana_dashboard.json`** (4 painéis importáveis).

**Números reais**:
- `catástrofe → health = 0.0` (5 penalidades × 1.0 / 5 = 100% desconto).
- `tudo OK → health = 98.6` (penalidades somam 0.07 → 100×(1−0.07/5) = 98.6).
- Série 30 dias: `health 93.7 → 11.0`, `PSI 0.065 → 0.749`.
- Prometheus payload: **807 bytes**, 6 métricas (`health`, `psi`, `ks`, `lat_p95`, `erro`, `alert_severity`).
- 5 regras de alerta (`MLDriftCritical`, `MLDriftWarning`, `MLHealthCritical`, `MLLatencyHigh`, `MLErrorRateHigh`).

**Insight do LLM (excelente)**:
- Health score é **lagging** — só cai **depois** que PSI se acumula.
- **Leading indicators** faltam: PSI por feature, taxa de drift acumulado, trend de curto prazo.
- Threshold estático é **pior** que **burn-rate SLO** (Google SRE).
- **Runbook** precisa de `owner` e `rollback criteria`, não só link.

**O que o leitor aprende**: health score com breakdown, dashboards 4-painéis, `/metrics` Prometheus, `for:` no Alertmanager (evita fadiga), anotação de deploy, cardinalidade de labels.

### 5.4. `04_retraining_triggers.ipynb` (21 células)

**Objetivo**: decidir **o que fazer** quando o drift dispara (não só "retreina").

**O que faz**:
- `decidir_acao()` — árvore com **6 ações** baseada em `(alerta, tendência, deploy_recente, performance_caiu, custo)`.
- Testa 8 cenários (ignorar, ajustar threshold, investigar, rollback, retraining, retraining_urgente).
- **Pipeline completo**: coleta → treina → avalia → gate → promove.
- **Janela deslizante** 70% antigo + 30% novo (previne catastrophic forgetting).
- **Shadow mode**: 100 requests, concordância `champion vs challenger`.
- **Canary**: 10% do tráfego, critérios de promoção.
- **ROI**: 3 cenários de volume.
- Insight via LLM.

**Números reais**:
- 8 cenários com ações corretas:
  - `tudo ok → IGNORAR`
  - `warning leve → AJUSTAR_THRESHOLD`
  - `warning + piora → INVESTIGAR`
  - `critical + deploy → ROLLBACK`
  - `critical sem deploy → RETRAINING`
  - `catástrofe → RETRAINING_URGENTE`
- **Dataset trivial saturado**: `champion = challenger = 1.0` em golden/novo/antigo. **Não distingue** (lição: `f1=1.0` significa dataset trivial, não modelo perfeito).
- **Shadow**: `100%` de concordância (dataset trivial).
- **Canary**: `PASSOU`. Challenger mais **confiante** (`0.805 vs 0.587`) porque vocabulário expandiu de `97 → 132` tokens.
- **ROI**: `pequeno (10k/dia) = +R$600`, `médio = +R$74.500`, `grande = +R$1.5M` — todos pagam com `delta_f1=0.03` e `impacto=R$0.10/erro`.

**Bug cosmético meu**: comentário "não compensa" contradiz `✓ paga` na tabela. **Fix conceitual**: `ROI` depende do **impacto por erro**. Se `impacto = R$0.01` (review trivial), `pequeno = +R$60 < R$300 custo = não paga`. Se `R$0.10`, paga.

**O que o leitor aprende**: retraining tem **6 respostas** (não 1), rollback > retraining quando deploy recente, janela 70/30 previne catastrophic forgetting, shadow mede em dados reais, canary reduz risco, ROI depende de **volume × impacto**, auto vs manual é decisão de design.

## 6. Erros Comuns / Armadilhas (todas vivenciadas)

### Detecção (nb 01)

**#1 — `mild` pode ser `CRITICAL` antes de `WARNING`**
- Sintoma: `PSI=0.325 (≥0.25)` com `KS=0.108 (stable)`.
- Causa: PSI vê **massa**; KS vê **forma**. 30% de drift no pool empurra massa para outro bin, mas CDFs ficam próximas.
- **Não é bug** — é o esperado. Use `mild` como **caso de teste** do detector: se classificar como `CRITICAL`, seus thresholds estão apertados.

**#2 — PSI em categórico com poucas categorias perde sensibilidade**
- Sintoma: `label drift` no `extreme` → `PSI=0.08 (stable)` mas `χ²=10.8 (critical)`.
- Causa: 2 categorias → PSI soma só 2 termos. χ² compara frequências diretas.
- **Fix**: `PSI` para contínuo, `χ²` para categórico discreto.

**#3 — `InconsistentVersionWarning` ao carregar `.joblib` entre versões**
- Sintoma: `Trying to unpickle estimator TfidfVectorizer from version 1.5.2 when using version 1.9.1`.
- Causa: `toy_sentiment_model.joblib` treinado em 1.5.2, carregado em 1.9.1.
- **Fix**: pinar `scikit-learn` no container do serving (`==1.5.2`) ou retreinar ao atualizar.

### Métricas (nb 02)

**#4 — `list * float` em Python não funciona (só `list * int`)**
- Sintoma: `TypeError: can't multiply sequence by non-int of type 'float'`.
- Causa: Python só suporta `list * int`. Para "30% de A + 70% de B", precisa **amostrar**, não multiplicar.
- **Fix**: helper `misturar_batch(frac, n)` que gera cada elemento com `frac` de chance de vir do pool A.

**#5 — `equal_width` explode com distribuições concentradas**
- Sintoma: `mild=1.87` em `equal_width` vs `0.32` em `deciles`. `extreme=21.06`.
- Causa: bins de largura igual criam células vazias (`p=0 → clip(1e-6)`) que inflam o PSI.
- **Fix**: **sempre `quantile`** (deciles/quartis) para scores de modelo.

**#6 — `mean ± 2σ` para threshold de PSI falha com caudas longas**
- Sintoma: `threshold_crit = psi_ruins.mean() - 2*psi_ruins.std() = -1.72` (**negativo**).
- Causa: PSI de `extreme=12` puxa a média e infla a variância. `2σ` extrapola abaixo do zero.
- **Fix**: usar **quantis** (`p95` de bons, `p5` de ruins).

**#7 — Threshold canônico `0.10/0.25` gera 32% de falsos positivos neste domínio**
- Sintoma: `p95(bons) = 0.166`, mas `0.10` classifica **8/25** como warning+.
- Causa: `0.10` vem de crédito (Basel), onde dados são **muito estáveis**. Em NLP/LLM, vocabulário muda mais rápido.
- **Fix**: **calibrar** com histórico do domínio.

### Dashboards (nb 03)

**#8 — Health score é lagging, não leading**
- Sintoma: PSI sobe monotonicamente, health colapsa **depois**.
- Causa: health é função **agregada** de sinais que já dispararam.
- **Fix**: adicionar **leading indicators** (PSI por feature, trend de 3-7 dias, taxa de drift acumulado).

**#9 — Threshold estático é pior que burn-rate SLO**
- Sintoma: `PSI > 0.25` alerta mesmo se for `0.26 por 1min` (**fadiga de alerta**).
- Causa: threshold pontual não captura **persistência**.
- **Fix**: SLO com burn-rate ("PSI < 0.20 por 99% do tempo em 24h") — Google SRE. Deixado como **exercício** no EAI_10.

**#10 — `for:` no Alertmanager é obrigatório**
- Sem `for:`, alerta dispara no **primeiro scrape** que cruza threshold. PSI oscila `0.24 → 0.27 → 0.24` = 4 alertas falsos em 10min.
- **Fix**: `for: 30m` para warning, `for: 1h` para critical.

**#11 — PSI no dashboard ≠ PSI em serving**
- Dashboard mostra **agregado por dia** (p95 dos batches). Serving calcula **por batch** (1 por request).
- **Fix**: dashboard usa `p95` dos PSI diários (não média, que esconde picos).

**#12 — Labels de Prometheus têm cardinalidade**
- `{model, version}` OK (dezenas de séries). `{user_id}` = **desastre** (milhões de séries).
- **Fix**: **nunca** use `user_id`, `request_id`, `session_id` como label.

**#13 — Dashboard não substitui golden set rotulado**
- PSI alto = "distribuição mudou". **Não** = "modelo está ruim".
- **Fix**: PSI como **alerta**; `f1` em golden set como **confirmação** (nb 04).

### Retraining (nb 04)

**#14 — Retraining não é reflexo a drift**
- 6 ações possíveis. Sempre tente a **mais barata que resolve**: rollback > retraining; investigar > rollback.

**#15 — Catastrophic forgetting é real**
- Treinar **só** com dados novos (últimos 30 dias) faz o modelo "esquecer" padrões antigos.
- **Fix**: janela deslizante `70% recente + 30% histórico`.

**#16 — Golden set no treino = gate teatro**
- Se o golden set entra no `fit`, o modelo "decora" e o gate aprova qualquer coisa.
- **Fix**: holdout **antes** do `fit`.

**#17 — Canary sem métrica real = teatro**
- Sem rótulo em produção, canary mede só `health`, `latência`, `erro` — **não `f1` real**.
- **Fix**: feedback do usuário (thumbs up/down) ou shadow com dados rotulados.

**#18 — Shadow mode dobra o custo de inferência**
- 2 modelos rodando. Em alto volume, pesa. Rode só quando retraining é **provável**, não 24/7.

**#19 — Manual approval = lentidão**
- Humano no loop adiciona **horas-dias**. Modelo ruim continua servindo durante espera.
- **Fix**: **rollback automático** antes de esperar aprovação.

**#20 — ROI depende de `impacto_por_erro`, não só de volume**
- Exemplo: `10k req/dia × delta_f1 0.03 × impacto R$0.10 = R$900/mês` (paga). Mas `× R$0.01 = R$90/mês` (**não paga**, custo R$300).
- **Fix**: medir impacto em **negócio** (R$ por erro), não só `f1`.

**#21 — Drift sazonal ≠ drift real**
- Black Friday, Natal, volta às aulas mudam distribuição **temporariamente**.
- **Fix**: esperar sazonalidade passar antes de retreinar.

**#22 — Retraining + redesenho = projeto, não pipeline**
- Drift **estrutural** (mudou o que o modelo prevê) **não resolve** com retraining. Precisa de novo modelo, features, problema.
- **Fix**: distinguir "drift de distribuição" (retraining resolve) de "drift estrutural" (projeto de semanas).

**#23 — Métricas de negócio > métricas de modelo**
- `f1=0.95` pode ser **pior** que `0.90` se as predições erradas são nos casos de **alta receita**.
- **Fix**: medir impacto em negócio, não só `f1`.

**#24 — Canary sem rollback automático = risco**
- Se o canary degrada, precisa reverter **automaticamente** `@canary → @archived`.
- **Fix**: automação, não confiar no on-call.

**#25 — O gate é o mesmo para retraining e para PR**
- Não crie 2 gates. `rodar_pipeline()` reusa `f1_score` + `tolerance` + `baseline` do `01/04`. **DRY**.

## 7. O que não está aqui

- **Versionamento de prompt com golden set, cache semântico, A/B contínuo** → `04_LLMOps/`
- **RAG em produção, ingestão contínua, escalabilidade vetorial** → `05_RAG_Production/`
- **Observabilidade de agente (traces), memória, permissões, evals contínuas** → `06_AgentOps/`
- **Custo por token, cost-per-useful-agent** → `07_FinOps_e_Custos/`
- **Burn-rate SLO** (Google SRE) — mencionado, não exercitado
- **Conformal prediction / calibration** — mencionado (canary `0.805` vs `0.587`), não exercitado
- **Data quality (Great Expectations, Pandera)** — mencionado no `01/04`, não exercitado
- **A/B testing estatístico** (teste de hipótese, poder estatístico) — coberto em `04_LLMOps/04`

## 8. Conexões com outros módulos

**Vem de**:

| Origem | O que fornece |
|---|---|
| `01_Fundamentos_MLOps/01` | Drift sintético (o "hello world" do drift) |
| `01_Fundamentos_MLOps/03` | `@champion` no MLflow (modelo monitorado) |
| `01_Fundamentos_MLOps/04` | Gate de CI/CD (reusado no nb 04) |
| `02_ML_Production/01` | Latências do container (operacional) |
| `02_ML_Production/04` | Registry multi-modelo (alertas por `model` + `version`) |

**Vai para**:

| Destino | O que consome |
|---|---|
| `04_LLMOps/02_caching_semantico` | Drift de embedding (não só de score) |
| `04_LLMOps/03_roteamento_em_producao` | Health score decide roteamento (canary) |
| `04_LLMOps/04_ab_testing_llm` | Shadow mode do nb 04 aplicado a LLM |
| `05_RAG_Production/03_monitoramento_de_retrieval` | PSI em similaridade de embedding |
| `06_AgentOps/05_avaliacao_continua` | Golden set + eval contínua (retraining de agente) |
| `07_FinOps_e_Custos` | ROI do nb 04 aplicado a custo por token |

**Como usar `Agente_de_Vendas` como case study**:

| Notebook | Como usar |
|---|---|
| `01_drift_detection` | `logs/requisicoes.db` como fonte de latência e tipos (fallback sintético se ausente) |
| `02_psi_e_metricas` | (não usado diretamente — foco em PSI de score) |
| `03_dashboards` | Latências viram painel; `tools_usadas` vira série |
| `04_retraining_triggers` | `avaliacao_do_agente.ipynb` (13 perguntas) como golden set |

## 9. FAQ

**P1. Por que PSI e não KS?**
PSI é **padrão de indústria** (Basel), interpretável (`<0.1/<0.25`), e sensível a **massa**. KS é sensível a **forma** (CDFs). Os dois juntos cobrem os 2 casos. Use PSI como **primário**, KS como **confirmação**.

**P2. Por que `mild` deu `CRITICAL` e não `WARNING`?**
Porque 30% de drift no pool já empurra PSI para `0.32` (> 0.25). **Não é bug** — é o esperado. `WARNING` seria um drift de ~15%.

**P3. Por que `threshold_crit` deu negativo?**
`mean − 2σ` falha com cauda longa (PSI de `extreme=12` puxa a média e infla a variância). **Fix**: usar quantis (`p5` de ruins).

**P4. Por que `equal_width` explodiu?**
Bins de largura igual criam células vazias (`p=0 → clip(1e-6)`), inflando o PSI. **Sempre `quantile`** para scores.

**P5. Por que `champion` e `challenger` têm `f1=1.0` no nb 04?**
Dataset trivial (200 amostras de ~30 templates). **`f1=1.0` significa "dataset trivial", não "modelo perfeito"**. Em produção, `0.7-0.9` é normal.

**P6. Por que challenger é mais confiante (0.805 vs 0.587)?**
Vocabulário expandiu de `97 → 132` tokens (gírias 2026). Challenger reconhece mais termos e dá scores mais extremos. **Cuidado**: confiança alta não é qualidade — overfit pode ser super confiante e errado.

**P7. Health score tem threshold "canônico"?**
Não. `80/50` é convenção. Calibre com seus dados: rode em batches históricos "bons" e "ruins", veja onde cada um cai.

**P8. Quando usar `for:` no Alertmanager?**
**Sempre**. Sem `for:`, alerta dispara no primeiro scrape. Com `for: 30m`, você elimina 90% dos falsos positivos por ruído. Só alertas com `for:` são **sinais**; os outros são **ruído**.

**P9. Preciso de Prometheus + Grafana em produção?**
Se você tem **1 modelo**, dashboard local (matplotlib) resolve. Se tem **N modelos**, precisa de Prometheus + Grafana (padrão). Datadog/CloudWatch são alternativas pagas.

**P10. Quando `ROLLBACK` e quando `RETRAINING`?**
`ROLLBACK` se **deploy recente** (últimas 24h). O modelo novo é o culpado → reverter é mais barato e rápido. `RETRAINING` se **sem deploy recente** (drift real, modelo atual degradou).

**P11. Catastrophic forgetting — como detectar?**
Compare `f1_novo` e `f1_antigo` do challenger. Se `f1_novo > 0` mas `f1_antigo < -0.10`, o modelo esqueceu. **Fix**: janela 70/30.

**P12. Canary sem rótulo em produção — o que medir?**
`health`, `latência`, `taxa de erro`, **concordância com champion**. Se concordância > 95% e latência OK, é seguro. Se concordância < 80%, algo mudou (investigar).

**P13. Shadow mode é obrigatório?**
Não. É **recomendado** quando você tem **dúvida** sobre o challenger (dataset novo, arquitetura nova). Para retraining rotineiro (mesma arquitetura, dados "normais"), o gate já basta.

**P14. Quando automatizar retraining vs manual?**
**Auto**: drift rotineiro, ROI alto (volume × impacto), golden set robusto. **Manual**: domínio sensível (saúde, finanças), mudança estrutural, baixo volume. **Gate sempre** — humano ou auto, o gate roda.

**P15. `f1=1.0` é bom ou suspeito?**
**Suspeito**. Dataset trivial (poucos templates) satura. Em produção, `0.85-0.95` é bom. **Sempre** valide em dataset **não visto** (holdout, golden set).

## 10. Tags de Busca

`drift` `data-drift` `concept-drift` `label-drift` `psi` `ks` `chi2` `jensen-shannon` `kl-divergence` `threshold` `calibracao` `binning` `deciles` `quantis` `janela-deslizante` `health-score` `dashboard` `prometheus` `grafana` `alertmanager` `burn-rate` `slo` `retraining` `rollback` `shadow-mode` `canary` `catastrophic-forgetting` `golden-set` `roi` `auto-retraining` `manual-approval` `gate` `canais` `mild` `severe` `extreme`

---

**Versão**: 1.0
**Módulo pai**: EAI_10_MLOps_LLMOps_AgentOps
**Submódulo**: 03_Monitoramento_ML
**Última atualização**: 2026-12-10

---