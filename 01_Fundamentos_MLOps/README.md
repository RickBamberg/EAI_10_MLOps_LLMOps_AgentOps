# 01 — Fundamentos de MLOps

> **Modelo treinado ≠ modelo em produção.**
>
> Este submódulo fecha a lacuna entre "funciona no notebook" e "opera em produção" — com 4 notebooks que vão do ciclo de vida ao gate de CI/CD.

---

## 1. POR QUE ESTE SUBMÓDULO EXISTE

Você já sabe treinar modelos (EAI_08) e construir agentes (EAI_09). Mas o que acontece **depois** do `.fit()`?

- Como você sabe que o modelo que rodou ontem é o mesmo que roda hoje?
- Como você impede que um modelo pior entre em produção porque alguém "achou que estava melhor"?

Essas perguntas têm respostas concretas — e é isso que este submódulo ensina.

Não em abstrato, mas usando o **`Agente_de_Vendas` do EAI_09 como case study real** e construindo as ferramentas que fecham o ciclo:

- Versionamento.
- MLflow.
- Gate de CI/CD.

---

## 2. O QUE VOCÊ VAI VER

| Notebook | Camada | O que faz | Vem de onde |
|---|---|---|---|
| **01 — Ciclo de vida** | Conceito + hands-on | Do modelo `sklearn` ao serving com medição de latência e drift | Nenhum — é o ponto de partida |
| **02 — Versionamento** | Dados + modelo + prompt | As 4 dimensões: código, dados, modelo, **prompt**. A/B test honesto | `01` (usa o modelo toy) |
| **03 — MLflow** | Ferramenta | Tracking (4 runs) + Registry (`@champion`) + serving do registry | `02` (usa dataset e prompts versionados) |
| **04 — CI/CD** | Automação | Gate de 6 testes + challenger bom/ruim + promoção + rollback | `03` (usa o `@champion`) |

### Case study transversal

Os notebooks tentam usar `Projetos/Agente_de_Vendas/` (logs, `SYSTEM_PROMPT`) como exemplo de produção.

Se o projeto estiver ausente, cada notebook degrada para dados sintéticos **sem quebrar** — com aviso explícito.

---

## 3. SETUP

### 3.1. Opção A — Ambiente dedicado (recomendado)

Ambientes compartilhados entre EAI_01 até EAI_10 acumulam conflitos (OpenTelemetry, CrewAI, LangChain).

Para este submódulo, o mínimo é:

```bash
conda create -n esp_ai_eai10 python=3.11
conda activate esp_ai_eai10
pip install -r requirements.txt
python -m ipykernel install --user --name esp_ai_eai10 --display-name "Python (EAI_10)"
```

O `requirements.txt` do EAI_10 já inclui:

- `mlflow>=3.0`
- `scikit-learn>=1.5`
- `scipy>=1.16`
- `openai`
- `anthropic`
- `json-repair`
- `tabulate`
- `jupyterlab`
- `ipykernel`

**Atenção:** não instalar `mlflow-skinny` — veja a seção de armadilhas abaixo.

### 3.2. Opção B — Ambiente existente (`esp_ai`)

Se você já tem o ambiente e ele já funciona com MLflow, siga normalmente.

Se aparecer `ImportError: IS_TRACING_SDK_ONLY`, veja a seção de armadilhas abaixo.

### 3.3. Configuração do `.env`

Criar ou atualizar o arquivo `.env` na raiz do projetão:

```text
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-...
LLM_STRIP_SAFETY=true
```

---

## 4. COMO USAR

Execute **Run All** em cada notebook, na ordem:

`01 → 02 → 03 → 04`

Cada notebook termina com uma seção **Validação**.

**Me mande o checklist para eu confirmar antes de seguir.**

### 4.1. Artefatos gerados

Os artefatos são gerados fora do submódulo, na pasta `data/`:

| Artefato | Notebook |
|---|---|
| `data/toy_sentiment_model.joblib` | 01 |
| `data/versions/` | 02 |
| `data/mlflow/` | 03 |
| `data/ci_gate_log.jsonl` | 04 |

### 4.2. Tempo estimado

**Tempo total estimado:** aproximadamente 15–20 minutos.

A maioria é execução local; apenas 3 chamadas de LLM em todo o submódulo.

---

## 5. RESULTADOS VALIDADOS

**Ambiente de validação:** Windows, Python 3.11, MLflow 3.18.0 e scikit-learn 1.9.1.

### 5.1. Notebook 01 — Ciclo de vida

- Modelo toy:
  - `acc_treino = 1.0`
  - `vocab = 97`
  - Latência de serving: aproximadamente 2,1 ms.
- Drift sintético:
  - Confiança de 0,53 (versus aproximadamente 0,85 in-distribution).

### 5.2. Notebook 02 — Versionamento

- **Dataset:** `reviews_v1.csv`
  - 20 linhas.
  - Hash: `f878d6dabbcf`.
- **Modelo:**
  - Hash: `c6025af889c0`.
  - Sidecar `.meta.json` com `dataset_hash` e `env`.
- **Prompts:**
  - v1: hash `2ff23ec04bcd` (163 caracteres).
  - v2: hash `a1887979d643` (264 caracteres).
- **A/B test:**
  - `v1_incerto = 0%`.
  - `v2_incerto = 60%`.
  - Concordância: 40%.

### 5.3. Notebook 03 — MLflow

- 4 runs com vocabulário variando entre `97/97/97/55` (ngram aplicado).
- `@champion` → v1 (tie-break alfabético entre 4 runs com `f1 = 1.0`).
- Latência de serving: aproximadamente 5–10 ms (versus aproximadamente 2 ms do notebook 01 — overhead de metadata).

### 5.4. Notebook 04 — CI/CD

- **`@champion` v1:**
  - 6/6 testes aprovados.
  - `f1_macro = 1.0`.
  - `p95 = 2.32 ms`.

- **`challenger_ruim` v2 (label flip):**
  - 2 testes reprovados.
  - `f1 = 0.0`.
  - 0/10 no golden set.
  - <badge color="danger">Bloqueado</badge>

- **`challenger_bom` v3 (retreino):**
  - 6/6 testes aprovados.
  - `delta = 0.0`.
  - `p95 = 7.95 ms`.
  - <badge color="success">Promovido</badge>

- **Rollback:** v3 → v1 via 1 chamada de API.

---

## 6. ARMADILHAS CONHECIDAS

### 6.1. Ambiente

**Problema 1 — `mlflow-skinny` + `mlflow` no mesmo ambiente**

Erro:

```text
ImportError: IS_TRACING_SDK_ONLY
```

Correção:

```bash
pip uninstall -y mlflow-skinny
pip install --force-reinstall --no-deps "mlflow==3.18.0"
```

**Problema 2 — OpenTelemetry misturado**

Versões envolvidas:

- `1.46.1`
- `1.39.0`
- `0.67b1`
- `0.66b3`

Erros possíveis:

```text
ImportError: _MetricsHistogramAdvisory
ModuleNotFoundError: opentelemetry.proto
```

Correção:

- Recriar o ambiente; ou
- Alinhar as versões:

```bash
opentelemetry-api/sdk/proto/exporter==1.45.3
semantic-conventions==0.66b3
```

**Problema 3 — Incompatibilidade entre SciPy e scikit-learn**

Combinação problemática:

- `scipy 1.14`
- `sklearn 1.9`

Erro:

```text
ImportError: _promote
```

Correção:

```bash
pip install --upgrade "scipy>=1.16.0"
```

### 6.2. MLflow 3.x

| Problema | Correção |
|---|---|
| `artifact_path=` deprecated | Usar `mlflow.sklearn.log_model(modelo, name="model")`. |
| `_get_registered_model` removido | Usar `client.get_registered_model(name)`. |
| `rm.aliases` é `{alias: version}` | Inverter com `setdefault(...).append(...)`, não com dict comprehension. |
| `@challenger` órfão após promoção | Executar `client.delete_registered_model_alias(name, "challenger")` após `set_registered_model_alias(..., "champion", ...)`. |

### 6.3. Conceituais

- **`temperature=0` não é determinístico entre chamadas:** reduz a variabilidade, mas não a elimina.
- **Golden set não pode vir do treino:** se vier, o gate é teatro.
- **`data/mlflow/` cresce silenciosamente:** reexecutar 5 vezes gera 5 cópias. Delete para recomeçar.

---

## 7. O QUE VEM DEPOIS

Este submódulo é a base. Os próximos usam os artefatos daqui:

| Próximo submódulo | Conexão com este submódulo |
|---|---|
| **02_ML_Production** | O contrato `serve(texto) → dict` do notebook 01 vira endpoint FastAPI; o `@champion` do notebook 03 vira modelo servido via container. |
| **03_Monitoramento_ML** | O drift sintético do notebook 01 vira detector formal (PSI/KS); o gate do notebook 04 vira trigger de retraining em produção. |
| **04_LLMOps** | O versionamento de prompt do notebook 02 vira A/B estatístico com golden set; o cache semântico entra. |
| **05_RAG_Production** | Não usa diretamente este submódulo, mas reutiliza os padrões (versionamento, serving, monitoramento). |
| **06_AgentOps** | O gate do notebook 04 vira eval contínua (com LLM-juiz); traces de agente entram. |
| **07_FinOps_e_Custos** | Iterações × tokens × preço vira métrica de custo por pergunta. |

### Capstone pós-EAI_10

**MCP "da vida real" com observabilidade + evals + FinOps**, usando tudo o que este submódulo ensinou.

---

**Versão:** 1.0  
**Última atualização:** 2026-12-08

---