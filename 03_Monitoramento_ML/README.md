# 03 — Monitoramento de ML

> **Modelo bom no dia 1 pode ser ruim no dia 30 — sem ninguém fazer deploy.** Este submódulo ensina a detectar, visualizar e reagir à degradação em produção: PSI, KS, χ², health score, Prometheus, Alertmanager, e retraining com shadow + canary.

## Por que este submódulo existe

O `01_Fundamentos` mostrou que drift existe (drift sintético do nb 01). O `02_ML_Production` mostrou como servir. Mas **o que fazer quando o modelo em produção começa a degradar**? Como **saber** que está degradando **antes** de o usuário reclamar?

Este submódulo é a resposta. Não em teoria — em **código que roda** e **números medidos** no seu ambiente.

## O que você vai ver

| Notebook | Camada | O que faz | Vem de onde |
|---|---|---|---|
| **01 — Drift Detection** | Detecção | PSI, KS, χ². `DriftDetector` reutilizável | `01_Fundamentos/01` (drift sintético) |
| **02 — PSI e Métricas** | Profundidade | Decomposição do PSI, calibração, janela deslizante, JS/KL | `01` (o detector) |
| **03 — Dashboards** | Visualização | Health score, série temporal, Prometheus, Grafana, Alertmanager | `01` + `02` (alertas e métricas) |
| **04 — Retraining** | Ação | Árvore de decisão (6 ações), shadow, canary, ROI | `01_Fundamentos/04` (gate) |

**Fio condutor**: o `@champion` do `01_Fundamentos` é monitorado do início ao fim. No nb 01, é o modelo do detector. No nb 03, é o health score. No nb 04, é o baseline do retraining.

## Setup

### Opcional — ambiente dedicado

Se o `esp_ai` já está funcionando com MLflow, siga. Se não, crie ambiente novo:

```bash
conda create -n esp_ai_eai10 python=3.11
conda activate esp_ai_eai10
pip install -r requirements.txt
python -m ipykernel install --user --name esp_ai_eai10 --display-name "Python (EAI_10)"
```

O `requirements.txt` do EAI_10 **já inclui** tudo. **Dependência nova** deste submódulo:  

prometheus-client>=0.20  

### `.env` na raiz do projetão

```env
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
LLM_STRIP_SAFETY=true
```

## Como usar

**Run All** em cada notebook, na ordem `01 → 02 → 03 → 04`. Cada notebook termina com **Validação**.

**Pré-requisito**: `01_Fundamentos_MLOps` completo (`data/mlflow/mlflow.db` com `@champion`).

**Tempo total estimado**: ~60s (a maioria é local; 4 chamadas de LLM, uma por notebook).

## Resultados validados (Windows 11, Python 3.11)

**Notebook 01 — Drift Detection**:
- `stable → ✓ STABLE` (score PSI=0.014, KS=0.04)
- `mild → ✗ CRITICAL` (PSI=0.325, KS=0.108 stable) — **PSI vê massa, KS vê forma**
- `severe → ✗ CRITICAL` (PSI=0.942, KS=0.230)
- `extreme → ✗ CRITICAL` (PSI=12.04, KS=0.48)
- `label drift` no `extreme`: `PSI=0.08 (stable)` mas `χ²=10.8 (critical)` — **χ² detecta primeiro**

**Notebook 02 — PSI e Métricas**:
- Decomposição `mild`: **71% do PSI em 1 único bin** (`0.434-0.572`, contribuição `0.2314` de `0.3248`)
- Bins mudam status: `deciles=0.325 (critical)`, `quartis=0.087 (stable)`, `equal_width=1.87 (explode)`
- Calibração: `p95(bons)=0.166`, `p5(ruins)=1.093` — separação **limpa**
- **32% de falsos positivos** com threshold canônico `0.10`
- Janela deslizante: `sem 12 vs treino=3.42 (critical)`, `sem 12 vs sem 11=0.109 (warning)` — **31× de diferença**

**Notebook 03 — Dashboards**:
- `catástrofe → health = 0.0`, `tudo OK → 98.6`
- Série 30 dias: `health 93.7 → 11.0`, `PSI 0.065 → 0.749`
- Prometheus payload: **807 bytes**, 6 métricas
- 5 regras de alerta, 4 painéis Grafana

**Notebook 04 — Retraining**:
- 8 cenários com ações corretas (`IGNORAR`, `AJUSTAR_THRESHOLD`, `INVESTIGAR`, `ROLLBACK`, `RETRAINING`, `RETRAINING_URGENTE`)
- **Dataset trivial saturado**: `champion = challenger = 1.0` (lição: `f1=1.0` não distingue)
- Shadow: `100%` de concordância (dataset trivial)
- Canary `PASSOU` (challenger mais confiante: `0.805 vs 0.587`)
- ROI: `pequeno +R$600`, `médio +R$74.5k`, `grande +R$1.5M`

## Armadilhas conhecidas

**Detecção**:
- **`mild` pode ser `CRITICAL` antes de `WARNING`** (PSI vê massa, KS vê forma) — não é bug
- **PSI em categórico com poucas categorias perde sensibilidade** (use χ²)
- **`InconsistentVersionWarning`** ao carregar `.joblib` entre versões de sklearn

**Métricas**:
- **`list * float` em Python não funciona** (use `misturar_batch(frac, n)`)
- **`equal_width` explode** com distribuições concentradas (sempre `quantile`)
- **`mean ± 2σ` falha** com caudas longas (use `p95`/`p5`)
- **Threshold canônico `0.10`** gera **32% de falsos positivos** em NLP/LLM (calibre)

**Dashboards**:
- **Health score é lagging** — só cai depois que PSI se acumula
- **`for:` no Alertmanager** é obrigatório (evita fadiga)
- **Labels de Prometheus** — nunca `user_id` (cardinalidade explode)
- **Dashboard não substitui golden set** (PSI ≠ modelo ruim)

**Retraining**:
- **Retraining não é reflexo a drift** — 6 ações, sempre a mais barata
- **Catastrophic forgetting** — janela 70/30 (recente + histórico)
- **Golden set no treino = gate teatro** — sempre holdout
- **Canary sem rótulo** mede só `health`/`latência`, não `f1` real
- **Shadow dobra custo** — rode só quando retraining é provável
- **Manual approval = lentidão** — rollback automático antes
- **ROI depende de `impacto_por_erro`**, não só volume
- **Drift sazonal ≠ drift real** — espere passar antes de retreinar

## O que vem depois

- **`04_LLMOps`** — drift de embedding (não só de score); cache semântico; A/B contínuo; roteamento.
- **`05_RAG_Production`** — drift de retrieval (similaridade, top-k); ingestão contínua.
- **`06_AgentOps`** — `06_AgentOps/04_traces_de_execucao` (trace como "drift" de comportamento); `05_avaliacao_continua` (eval + retraining de agente).
- **`07_FinOps_e_Custos`** — ROI do nb 04 aplicado a custo por token.
- **Capstone (MCP "da vida real")** — observabilidade completa + evals + FinOps.

---

**Versão**: 1.0 · **Última atualização**: 2026-12-10

---