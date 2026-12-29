## AGENT_CONTEXT — 01_Diabetes_MLOps

> **Propósito:** Contexto técnico completo do projeto Diabetes MLOps (migrado para o padrão EAI_10).  
> **Última atualização:** Dezembro de 2026  
> **Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
> **Submódulo:** `Projetos/01_Diabetes_MLOps`

---

## 1. RESUMO EXECUTIVO

**Objetivo:** Sistema de ML em produção para predição de diabetes (classificação binária).

**Dataset:** Pima Indians Diabetes — 768 pacientes, 8 features, 268 positivos (34,9%).

**Stack:** scikit-learn + MLflow 3.x + FastAPI + Flask + Docker.

**Modelo final:** `RandomForestClassifier`:

- `n_estimators=200`
- `max_depth=10`
- `random_state=42`

### Métricas reais

Conjunto de teste de 30%, split estratificado e threshold 0.5:

| Métrica | Valor |
|---|---:|
| accuracy | 0.7489 |
| precision | 0.6825 |
| recall | 0.5309 |
| f1_score | 0.5972 |
| roc_auc | 0.8311 |

### Arquitetura

- **Pipeline:** `ColumnTransformer` (RobustScaler + StandardScaler + passthrough) + RandomForest.
- **Registro:** modelo `Diabetes_RF` no MLflow (registry local em `mlruns/`), alias `production`.
- **API:** FastAPI (`src/api/main.py`) — carrega de `artifacts/model_v1/`, **não** do registry. Threshold 0.3.
- **UI legada:** Flask (`app.py`) — formulário HTML, rota `/test_model`.
- **Decisão de arquitetura:** projeto **self-contained** — não usa `shared/bootstrap` nem `shared/llm_factory`. Paths resolvidos via `Path(__file__).resolve().parents[N]`.

---

## 2. ESTRUTURA DE ARQUIVOS

```text
01_Diabetes_MLOps/
│
├── AGENT_CONTEXT.md                 # Este arquivo (10 seções)
├── README.md                        # Pitch + resultados (7 seções)
├── Dockerfile                       # Build multi-API (ARG APP_TYPE=fastapi|flask)
├── app.py                           # Flask UI (rotas /, /test_model)
├── requirements.txt                 # Dependências do projeto
├── requirements_docker_fastapi.txt  # Dependências só da API FastAPI
├── requirements_docker_flask.txt    # Dependências só da UI Flask
│
├── _legacy/                         # Referências antigas, não usadas
│   ├── README_ant.md
│   ├── teste.txt
│   ├── ESTRUTURA_COMPLETA.txt
│   ├── Diabetes_ant.ipynb
│   ├── predict.py                   # Versão antiga (MLflow 2.x, quebrada)
│   └── load_model_mlflow.py         # Versão antiga (stage → alias)
│
├── artifacts/
│   └── model_v1/
│       ├── model.pkl                # RandomForest treinado
│       ├── preprocessor.pkl         # ColumnTransformer fitado
│       ├── metadata.json            # Métricas + timestamp
│       └── closure.md               # Sumário do modelo
│
├── data/
│   ├── raw/v1/
│   │   ├── diabetes.csv             # Dataset original (768 linhas)
│   │   └── test_cases.csv            # Casos para /test_model
│   ├── processed/                    # Vazio na migração
│   └── inference/v1/                 # Vazio — sample.json não existe
│
├── logs/                            # Logs do Flask (criado em runtime)
├── mlruns/                          # MLflow file store (recriado na migração)
│
├── monitoring/
│   └── drift_decision.md             # Decisão de drift (documento)
│
├── notebooks/
│   └── Diabetes_MLOps.ipynb          # Exploração + comparativo de modelos
│
├── src/
│   ├── api/
│   │   ├── main.py                   # FastAPI app
│   │   └── schemas.py                # Pydantic v2 (DiabetesRequest)
│   │
│   ├── config/
│   │   └── columns                   # COLUMN_MAPPING_PT_TO_EN (dict, sem extensão)
│   │
│   ├── data/
│   │   └── load_data.py              # carregar_dados()
│   │
│   ├── eda/
│   │   └── eda_basic.py              # boxplot, countplot
│   │
│   ├── features/v1/
│   │   ├── build_features.py         # build_rename, build_isnull
│   │   ├── rename_features.py        # RenameColumns (transformer)
│   │   └── zero_median_imputer.py    # ZeroMedianImputer (transformer)
│   │
│   ├── inference/v1/
│   │   ├── load_artifacts.py         # load_artifacts() → model, preprocessor
│   │   ├── predict.py                # Morto — shadowed por main.py; não usado
│   │   └── preprocess_input.py       # preprocess_input() → DataFrame PT
│   │
│   ├── models/
│   │   ├── base_model.py             # split_data()
│   │   ├── scaler.py                 # StandardScaler + scaler_misto (duplicado)
│   │   ├── scaler_minmax.py          # MinMaxScaler
│   │   ├── scaler_misto.py           # Duplicado de scaler.py
│   │   ├── smote.py                  # SMOTE (não usado no train.py)
│   │   └── v1/
│   │       ├── train.py              # Entry point de treino
│   │       ├── train_lr.py
│   │       ├── train_rf.py
│   │       ├── train_dt.py
│   │       ├── train_svc.py
│   │       ├── train_xgb.py
│   │       ├── pipeline.py           # Comparador de modelos (notebook)
│   │       ├── evaluate.py           # evaluate_model()
│   │       └── save_model.py         # save_artifacts()
│   │
│   ├── schemas/
│   │   └── request.py                # Schema EN (não usado)
│   │
│   └── utils/                        # Vazio
│
├── static/
│   └── style.css                     # CSS do Flask UI
│
├── templates/
│   ├── index.html                    # Formulário
│   ├── results.html                  # Resultado individual
│   └── test_results.html             # Resultado do /test_model
│
└── util/
    ├── init.py
    └── logging_config.py             # setup_loggers() para Flask
```

### Mudanças em relação à origem

Origem: `EAI_08_.../00_Diabetes_MLOps/`

- Renumerado `00_` → `01_`.
- `README_ant.md`, `teste.txt`, `ESTRUTURA_COMPLETA.txt` e `Diabetes_ant.ipynb` movidos para `_legacy/`.
- `predict.py` e `load_model_mlflow.py` (quebrados no MLflow 3.x e não usados) movidos para `_legacy/`.
- `mlruns/` recriado do zero (paths antigos removidos).
- `train.py`: MLflow 3.x (`name=`, `serialization_format="pickle"`, alias `production`).
- `schemas.py`: Pydantic v2 (`ConfigDict`).
- `main.py`: `model_dump()` + import morto removido.
- `Dockerfile`: `COPY` explícito (não `COPY . .`).

---

## 3. GLOSSÁRIO PT/EN

| Português (dataset) | Inglês (dataset original) | Descrição |
|---|---|---|
| Gravidez | Pregnancies | Número de gestações |
| Glicose | Glucose | Concentração de glicose (mg/dL) |
| Pressão arterial | BloodPressure | Pressão diastólica (mm Hg) |
| Espessura da pele | SkinThickness | Espessura do tríceps (mm) |
| Insulina | Insulin | Insulina sérica (μU/mL) |
| IMC | BMI | Índice de massa corporal |
| Diabetes Descendente | DiabetesPedigreeFunction | Função de pedigree |
| Idade | Age | Idade (anos) |
| Resultado | Outcome | 0 = Normal, 1 = Diabetes |

> **Atenção aos aliases da API:** o schema usa `Pressao_arterial`, `Espessura_da_pele`, `Diabetes_Descendente` (underscores, sem acento). Os nomes internos PT têm espaço/acento (`Pressão arterial`). O `preprocess_input.py` faz o mapeamento via `FEATURE_MAPPING`.

---

## 4. PADRÕES

### 4.1. Setup self-contained (não usa `shared/`)

Este projeto **não** usa `shared/bootstrap.py` nem `shared/llm_factory.py`.

Resolução de paths:

```python
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[N]
```

| Arquivo | Resolução |
|---|---|
| `src/models/v1/save_model.py` | `parents[3]` |
| `src/models/v1/train.py` | `parents[3]` |
| `src/inference/v1/load_artifacts.py` | `parents[3]` |
| `app.py` (raiz) | `parent` |
| `util/logging_config.py` | `parents[1]` |

**Por que não usar `bs`:** projeto autocontido; o Dockerfile usa build context = raiz do projeto (`01_Diabetes_MLOps/`). Introduzir `bs` exigiria copiar `shared/` no build, aumentando a complexidade sem ganho.

### 4.2. MLflow 3.x — padrão obrigatório

```python
import os

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"  # File store em manutenção desde 3.13

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]

mlflow.set_tracking_uri(
    f"file:///{str(PROJECT_ROOT / 'mlruns').replace(os.sep, '/')}"
)

mlflow.set_experiment("Diabetes_MLOps")

info = mlflow.sklearn.log_model(
    pipeline,
    name="model",                              # Não usar artifact_path=
    registered_model_name="Diabetes_RF",
    serialization_format="pickle",             # Evita skops_trusted_types no RF
)

client = MlflowClient()

client.set_registered_model_alias(
    "Diabetes_RF",
    "production",
    info.registered_model_version
)
```

**Nunca usar:**

| Padrão antigo | Padrão correto |
|---|---|
| `artifact_path=` | `name=` |
| `transition_model_version_stage` (removido) | `set_registered_model_alias` + `models:/<name>@<alias>` |
| `MlflowClient._get_registered_model` | `get_registered_model(name)` |
| `rm.aliases` como `{version: alias}` | `rm.aliases` é `{alias_name: version_str}` |

### 4.3. Pydantic v2

```python
from pydantic import BaseModel, Field, ConfigDict

class DiabetesRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    gravidez: int = Field(..., alias="Gravidez")
    # ...
```

No endpoint:

```python
data = payload.model_dump(by_alias=True)  # Não usar .dict()
```

### 4.4. API FastAPI

- **Entry point:**

```bash
uvicorn src.api.main:app --reload
```

- Carrega de `artifacts/model_v1/` (joblib), não do MLflow Registry.
- Aceita chaves PT (`Gravidez`) e EN (`gravidez`) — graças a `populate_by_name=True`.
- Threshold default: `0.3` (hardcoded no `def predict` local de `main.py`).

> **Atenção:** as métricas do `metadata.json` são de threshold 0.5 (`model.predict()` default). Há divergência entre métricas documentadas e threshold da API.

### 4.5. Documentação

- `AGENT_CONTEXT.md`: 10 seções (este arquivo).
- `README.md`: 7 seções.
- Rodapé obrigatório: Versão / Módulo pai / Submódulo / Última atualização.

---

## 5. NOTEBOOKS

| Arquivo | Status | Conteúdo |
|---|---|---|
| `notebooks/Diabetes_MLOps.ipynb` | Validado | Exploração, EDA, comparativo de modelos (`train_lr`, `train_rf`, `train_dt`, `train_svc`, `train_xgb` via `pipeline.py`), avaliação (`evaluate.py`), scalers, SMOTE e treino final via `src.models.v1.train`. |
| `_legacy/Diabetes_ant.ipynb` | Legado | Versão anterior, não usada. |

### Números reais do modelo final

Validados no retreino de dezembro de 2026, idênticos ao `metadata.json` — reprodutibilidade confirmada:

| Métrica | Valor |
|---|---:|
| accuracy | 0.7489 |
| precision | 0.6825 |
| recall | 0.5309 |
| f1_score | 0.5972 |
| roc_auc | 0.8311 |

**Divergência documentada:** o README antigo citava ROC-AUC 89,7% "com SMOTE". O `train.py` de produção não usa SMOTE — os números reais são os acima (ROC-AUC 83,1%).

A versão com SMOTE existe no notebook (exploração), não em produção.

---

## 6. ERROS COMUNS / ARMADILHAS

### 6.1. MLflow 3.13+ — file store em "modo de manutenção"

**Sintoma:**

```text
mlflow.exceptions.MlflowException: The filesystem tracking backend (e.g., './mlruns')
is in maintenance mode and will not receive further updates.
```

**Causa:** desde a versão 3.13, o file store é bloqueado por padrão.

**Correção:**

```python
import os

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
```

### 6.2. PermissionError: [WinError 5] Access is denied

**Sintoma:**

```text
PermissionError: [WinError 5] Access is denied: 'C:\\Users\\<OutroUsuario>'
```

**Causa:** MLflow tenta escrever em path de outro usuário/máquina.

O `mlruns/*/meta.yaml` contém `artifact_location` apontando para o path antigo (copiado de outra máquina).

Exemplo:

```text
file:///C:/Users/Jorge%20Maques/.../mlruns/...
```

**Correção:**

- Apagar `mlruns/` e recriar; ou
- Corrigir `artifact_location` no `meta.yaml`; ou
- Forçar URI absoluto:

```python
mlruns_path = Path(__file__).resolve().parents[3] / "mlruns"

mlflow.set_tracking_uri(
    f"file:///{str(mlruns_path).replace(os.sep, '/')}"
)
```

### 6.3. `artifact_path` deprecated → `name`

**Sintoma:** warning/erro no `log_model`.

**Correção:**

```python
mlflow.sklearn.log_model(
    pipeline,
    name="model",
    ...
)
```

### 6.4. RandomForest + skops

**Sintoma:** `TypeError` no `log_model` por tipos não confiáveis.

**Correção:**

```python
serialization_format="pickle"
```

Essa foi a opção escolhida. Alternativamente:

```python
skops_trusted_types=["sklearn.tree._tree.Tree"]
```

> **Atenção:** Pickle emite warning de segurança do MLflow (esperado, não é erro).

### 6.5. Stages removidos no MLflow 3.x

**Sintoma:** `transition_model_version_stage` não existe.

**Correção:** utilizar aliases:

```python
client.set_registered_model_alias(
    "Diabetes_RF",
    "production",
    version
)

# Carregamento:
models:/Diabetes_RF@production
```

### 6.6. Pydantic v2

| Pydantic v1 (quebra) | Pydantic v2 (correto) |
|---|---|
| `request.dict()` | `request.model_dump()` |
| `class Config: allow_population_by_field_name = True` | `model_config = ConfigDict(populate_by_name=True)` |
| `Field(..., alias="Gravidez")` | Continua igual. |

### 6.7. `train_xgb.py` — `use_label_encoder=False`

**Sintoma:** `TypeError` no XGBoost ≥ 2.x (argumento removido).

**Correção:** remover o argumento:

```python
XGBClassifier(
    random_state=42,
    eval_metric="logloss"
)
```

### 6.8. Import morto em `main.py` (efeito colateral)

O import:

```python
from src.inference.v1.predict import predict
```

Era sobrescrito pela `def predict(...)` local.

Porém, o import executava `mlflow.set_tracking_uri("http://127.0.0.1:5000")` no topo do `predict.py`, apontando o MLflow para um servidor inexistente.

**Correção:** import removido de `main.py`. `predict.py` foi movido para `_legacy/`.

### 6.9. Data leakage (pré-existente, documentado, não corrigido)

Em `train.py`, `preprocess_data(df)` (imputação pela mediana) roda antes do `train_test_split`.

A mediana vê o conjunto de teste.

**Correção futura:** mover a imputação para dentro do `ColumnTransformer` (`fit` somente no treino).

### 6.10. Custom transformers não estão no pipeline logado

`train.py` usa funções (`build_rename`, `build_isnull`), não as classes `RenameColumns`/`ZeroMedianImputer`.

**Consequência positiva:** o pipeline logado não contém classes customizadas, portanto não precisa de `code_paths` no `log_model`.

### 6.11. `curl` no PowerShell é alias de `Invoke-WebRequest`

**Sintoma:** `-H`/`-d` não reconhecidos.

**Correção:** utilizar:

- `curl.exe` (binário real).
- `Invoke-RestMethod` (nativo).
- Python `requests`.

**Atenção:** mesmo com `curl.exe`, JSON com aspas simples `'...'` no PowerShell pode falhar (quoting).

Preferir `Invoke-RestMethod` com hashtable:

```powershell
@{...} | ConvertTo-Json
```

### 6.12. `model.pkl` treinado em sklearn 1.5.2 vs. `esp_ai` (versão maior)

**Sintoma:** `InconsistentVersionWarning` ao carregar.

**Impacto:** apenas warning.

**Correção:** retreinar no ambiente atual (já feito no retreino de dezembro de 2026).

### 6.13. `scaler_misto_data` duplicado

Existe em `scaler.py` e `scaler_misto.py`, com `remainder='passthrough'` (versus `drop` + `PASS_COLS` no `train.py`).

O comportamento é equivalente no caso atual, mas inconsistente.

**Status:** documentado; não corrigido (minimal-diff).

### 6.14. `base_model.py::split_data` ignora parâmetros

A assinatura aceita `test_size`/`random_state`, mas o corpo usava valores hardcoded.

**Status:** corrigido (parâmetros propagados).

### 6.15. `evaluate.py` — `target_names=['Normal', 'Fraude']`

Copy-paste de outro projeto.

**Status:** corrigido para `'Diabetes'`.

### 6.16. `index.html` — `<form>` aninhado, `<script>` fora do `<body>`

Problema restrito à UI; não bloqueia a execução.

**Status:** correção opcional.

### 6.17. Threshold divergente: métricas (0.5) vs. API (0.3)

As métricas do `metadata.json` são de `model.predict()` default (0.5).

A API usa 0.3.

**Status:** documentado; alinhar em próximo passo.

---

## 7. O QUE NÃO ESTÁ AQUI

- **ChromaDB / RAG / LLMOps:** este projeto não usa (não utiliza `shared/llm_factory`, `chroma_db` etc.).
- **AgentOps / FinOps:** não se aplica.
- **Notebooks dos submódulos 01–07 do EAI_10:** ficam na raiz do EAI_10.
- **Dataset bruto completo:** `diabetes.csv` (768 linhas) em `data/raw/v1/` — não reproduzido neste documento.
- **`sample.json`:** citado no README antigo, não existe (removido das referências).
- **`mlruns/` antigo:** apagado na migração (path de outro usuário). Novo `mlruns/` gerado no retreino.

---

## 8. CONEXÕES COM OUTROS MÓDULOS

| Módulo / Componente | Conexão |
|---|---|
| `EAI_10_MLOps_LLMOps_AgentOps/01_Fundamentos_MLOps` | Conceitos de pipeline, MLflow e registry — este projeto é a aplicação prática. |
| `EAI_10_MLOps_LLMOps_AgentOps/02_ML_Production` | Padrões FastAPI + Pydantic v2 (aqui a API é simples, sem factory). |
| `EAI_10_MLOps_LLMOps_AgentOps/03_Monitoramento_ML` | `monitoring/drift_decision.md` dialoga com esse submódulo. |
| `Projetos/02_Deteccao_Fraudes_MLOps` | Próximo projeto da migração; mesmo padrão MLflow 3.x + Pydantic v2. |
| `shared/bootstrap.py` | Não usado (self-contained). |
| `data/mlflow/mlflow.db` | Não usado — este projeto usa `mlruns/` local. |

---

## 9. FAQ

### 1. Por que a API carrega de `artifacts/` e não do MLflow Registry?

Decisão de migração (minimal-diff): o código já funcionava com `joblib.load("artifacts/model_v1/...")`.

O `load_model_mlflow.py` estava quebrado no MLflow 3.x (stages) e não era usado.

O alias `production` existe no registry para consulta/uso futuro.

### 2. Por que o modelo se chama `Diabetes_RF` e não `Diabetes_MLOps`?

`Diabetes_RF` já existia no `mlruns/` e no `train.py`.

O README antigo citava `Diabetes_MLOps` (divergência). Padronizamos em `Diabetes_RF`.

A experiment (não o modelo) chama-se `Diabetes_MLOps`.

### 3. Onde estão os números do README antigo (ROC-AUC 89,7% com SMOTE)?

Não são reais para o modelo de produção.

O `train.py` não usa SMOTE.

Números reais: ROC-AUC 83,1%. A versão com SMOTE existe no notebook (exploração).

### 4. O que é `MLFLOW_ALLOW_FILE_STORE=true`?

Opt-out do bloqueio do file store no MLflow 3.13+.

Sem ele, `mlflow.set_experiment` falha com `MlflowException`.

### 5. Por que `mlruns/` foi apagado e recriado?

O `meta.yaml` continha `artifact_location` apontando para:

```text
C:\Users\Jorge Maques\...
```

Era outra máquina e causava `PermissionError`.

Apagar e recriar resolveu.

### 6. O `model.pkl` antigo (sklearn 1.5.2) ainda funciona?

Foi substituído pelo retreino (dezembro de 2026) no `esp_ai`.

O `metadata.json` tem o timestamp novo.

Se aparecer `InconsistentVersionWarning`, é apenas warning.

### 7. Como rodar o treino?

Executar da raiz do projeto:

```bash
python -m src.models.v1.train
```

Gera run no `mlruns/`, registra `Diabetes_RF`, define o alias `production` e salva os artefatos.

### 8. Como subir a API?

```bash
uvicorn src.api.main:app --reload
```

Documentação da API:

```text
http://127.0.0.1:8000/docs
```

### 9. A API aceita chaves em português ou inglês?

Ambos.

`populate_by_name=True` no Pydantic v2 permite:

```json
{"Gravidez": 1}
```

ou:

```json
{"gravidez": 1}
```

O `preprocess_input.py` normaliza os dados.

### 10. Qual o threshold de decisão?

0.3 (hardcoded no `def predict` local de `main.py`).

Não é configurável via request.

> **Atenção:** as métricas documentadas são de threshold 0.5.

### 11. Por que `train.py` não usa as classes `RenameColumns`/`ZeroMedianImputer`?

Usa funções equivalentes (`build_rename`, `build_isnull`).

Consequência: o pipeline logado não contém classes customizadas, portanto não precisa de `code_paths`.

### 12. O que é o `app.py` Flask?

UI legada (formulário HTML + `/test_model`).

Não é usada pela API FastAPI. É mantida para demonstração.

O Dockerfile suporta `ARG APP_TYPE=flask`.

### 13. Como rodar o Flask?

Executar da raiz:

```bash
python app.py
```

Requer:

- `artifacts/model_v1/`
- `data/raw/v1/test_cases.csv`

### 14. O `columns` (sem extensão) é usado?

Contém `COLUMN_MAPPING_PT_TO_EN`.

Não é importado por nenhum script do fluxo principal. Mantido como referência.

### 15. O que é `monitoring/drift_decision.md`?

Documento de decisão sobre drift.

Não há código de monitoramento. O documento dialoga com o submódulo `03_Monitoramento_ML`.

---

## 10. TAGS DE BUSCA

```text
#mlops
#diabetes
#random-forest
#mlflow-3
#pydantic-v2
#fastapi
#flask
#custom-transformers
#column-transformer
#smote
#model-registry
#alias-production
#data-leakage
#self-contained
#migracao-eai10
#file-store
#skops-pickle
#threshold-divergente
```

---

**Versão:** 2.0 (padrão EAI_10)  
**Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
**Submódulo:** `Projetos/01_Diabetes_MLOps`  
**Última atualização:** Dezembro de 2026

---