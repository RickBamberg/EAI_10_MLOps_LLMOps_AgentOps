## 🏥 01_Diabetes_MLOps — Predição de Diabetes com MLflow 3.x

Sistema completo de **predição de diabetes** com pipeline scikit-learn, MLflow 3.x (registry + alias), API FastAPI (Pydantic v2) e UI Flask legada. Migrado para o padrão EAI_10.

---

## 1. PITCH

Prever diabetes em pacientes (Pima Indians, 768 registros) com um pipeline reprodutível de feature engineering + RandomForest, rastreado no MLflow e servido via API REST.

Projeto autocontido, com decisões de migração documentadas:

- MLflow 3.x.
- Pydantic v2.
- Paths absolutos.

---

## 2. O QUE VOCÊ VAI VER

| Componente | Arquivo | O que faz |
|---|---|---|
| **Treino** | `src/models/v1/train.py` | Pipeline + RandomForest + MLflow (run, registry, alias `production`) |
| **Feature engineering** | `src/features/v1/build_features.py` | `build_rename` (EN → PT), `build_isnull` (zeros → mediana) |
| **Custom transformers** | `src/features/v1/*.py` | `RenameColumns`, `ZeroMedianImputer` (usados no notebook) |
| **API FastAPI** | `src/api/main.py` + `schemas.py` | `POST /predict`, aceita chaves PT e EN |
| **Inferência** | `src/inference/v1/load_artifacts.py` + `preprocess_input.py` | Carrega `artifacts/model_v1/` + normaliza input |
| **UI Flask (legada)** | `app.py` + `templates/` | Formulário HTML + `/test_model` |
| **Comparador de modelos** | `src/models/v1/pipeline.py` + `train_*.py` | LR, RF, DT, SVC, XGB (notebook) |
| **Avaliação** | `src/models/v1/evaluate.py` | Métricas + matriz de confusão |
| **Docker** | `Dockerfile` | `ARG APP_TYPE=fastapi\|flask` |
| **MLflow** | `mlruns/` | File store local (recriado na migração) |

---

## 3. SETUP

### 3.1. Ativar o ambiente

O ambiente `esp_ai` já possui MLflow 3.18, scikit-learn 1.9 e SciPy 1.17.

```powershell
conda activate esp_ai
```

### 3.2. Instalar dependências do projeto

```powershell
pip install -r requirements.txt
```

### 3.3. Dependências específicas (opcional)

Caso queira instalar somente as dependências da API ou do Flask:

```powershell
pip install -r requirements_docker_fastapi.txt
pip install -r requirements_docker_flask.txt
```

### 3.4. Requisitos mínimos

| Dependência | Versão mínima |
|---|---|
| Python | 3.11 |
| MLflow | ≥ 3.0 |
| scikit-learn | ≥ 1.5 |
| Pydantic | ≥ 2 |
| SciPy | ≥ 1.16 |

---

## 4. COMO USAR

### 4.1. Treinar o modelo

Executar na raiz do projeto:

```powershell
python -m src.models.v1.train
```

O treinamento gera:

- Run no `mlruns/` (experiment `Diabetes_MLOps`).
- Modelo registrado como `Diabetes_RF`, com alias `production`.
- Artefatos em `artifacts/model_v1/`:
  - `model.pkl`
  - `preprocessor.pkl`
  - `metadata.json`

### 4.2. Subir a API

```powershell
uvicorn src.api.main:app --reload
```

Documentação Swagger:

`http://127.0.0.1:8000/docs`

### 4.3. Realizar predições

A API aceita chaves em português ou inglês.

**Opção A — Chaves em português**

```powershell
# PowerShell nativo (recomendado)
$body = @{
    Gravidez = 1
    Glicose = 85
    Pressao_arterial = 66
    Espessura_da_pele = 29
    Insulina = 80
    IMC = 26.6
    Diabetes_Descendente = 0
    Idade = 31
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict" `
    -Method Post `
    -Body $body `
    -ContentType "application/json"
```

**Opção B — Chaves em inglês**

```powershell
$body = @{
    gravidez = 1
    glicose = 85
    pressao_arterial = 66
    espessura_da_pele = 29
    insulina = 80
    imc = 26.6
    diabetes_descendente = 0
    idade = 31
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict" `
    -Method Post `
    -Body $body `
    -ContentType "application/json"
```

**Resposta esperada:**

```json
{
    "probability": 0.0425,
    "prediction": 0,
    "threshold": 0.3
}
```

<badge color="warning">Atenção</badge> No PowerShell, `curl` é um alias de `Invoke-WebRequest`. Use `Invoke-RestMethod` ou `curl.exe` (com aspas duplas escapadas).

### 4.4. Consultar experimentos no MLflow

```powershell
mlflow ui --backend-store-uri ./mlruns
```

Interface:

`http://127.0.0.1:5000`

### 4.5. Executar Flask (UI legada)

```powershell
python app.py
```

Endereços:

- Formulário: `http://127.0.0.1:5000`
- Casos de teste: `http://127.0.0.1:5000/test_model`

### 4.6. Executar com Docker

**FastAPI**

```powershell
docker build -t diabetes-api:v1 --build-arg APP_TYPE=fastapi .
docker run -p 8000:8000 diabetes-api:v1
```

**Flask**

```powershell
docker build -t diabetes-ui:v1 --build-arg APP_TYPE=flask .
docker run -p 5000:5000 diabetes-ui:v1
```

---

## 5. RESULTADOS VALIDADOS

**Dataset:** Pima Indians — 768 pacientes, 8 features, 268 casos positivos de diabetes (34,9%).

**Configuração do treinamento:**

- Split: 70/30 estratificado.
- `random_state=42`.
- Modelo: `RandomForestClassifier`.
- `n_estimators=200`.
- `max_depth=10`.
- `random_state=42`.

**Threshold das métricas:** 0.5 (`model.predict()` default).

**Threshold da API:** 0.3.

### 5.1. Métricas do modelo

| Métrica | Valor |
|---|---:|
| Accuracy | 0.7489 |
| Precision | 0.6825 |
| Recall | 0.5309 |
| F1-score | 0.5972 |
| ROC-AUC | 0.8311 |

**Validação:** retreino de dezembro de 2026, com resultados idênticos ao `metadata.json` — reprodutibilidade confirmada.

### 5.2. Divergências documentadas

<badge color="warning">Divergência 1 — SMOTE</badge>

O README antigo citava ROC-AUC de 89,7% "com SMOTE".

O `train.py` de produção não utiliza SMOTE. Os números reais são os apresentados nesta seção.

A versão com SMOTE existe no notebook, na etapa de exploração.

<badge color="warning">Divergência 2 — Threshold</badge>

As métricas acima foram calculadas com threshold 0.5, enquanto a API utiliza 0.3.

- Threshold 0.3: tende a aumentar o recall e reduzir a precision.
- Threshold 0.5: é o utilizado nas métricas documentadas.

**Próximo passo:** alinhar os thresholds, recalculando as métricas em 0.3 ou configurando o threshold via request.

---

## 6. ARMADILHAS CONHECIDAS

| Armadilha | Sintoma | Correção |
|---|---|---|
| MLflow 3.13+ bloqueia file store | `MlflowException: ... maintenance mode` | `os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"` |
| `mlruns/` com path de outra máquina | `PermissionError: ... 'C:\Users\...'` | Apagar `mlruns/` e recriar, ou configurar URI absoluto `file:///...` |
| `artifact_path` deprecated | Warning/erro no `log_model` | Usar `name="model"` |
| RandomForest + skops | `TypeError` no `log_model` | `serialization_format="pickle"` (ou `skops_trusted_types`) |
| Stages removidos | `transition_model_version_stage` não existe | Usar alias `production` + `models:/Diabetes_RF@production` |
| Pydantic v2 | `.dict()` / `class Config` | `.model_dump()` / `ConfigDict(populate_by_name=True)` |
| `train_xgb.py` | `use_label_encoder` removido no XGBoost ≥ 2 | Remover o argumento |
| `curl` no PowerShell | `-H` / `-d` não reconhecidos | `Invoke-RestMethod`, `curl.exe` ou Python `requests` |
| Data leakage | Imputação antes do split | Documentado; correção futura = mover para `ColumnTransformer` |
| `model.pkl` com sklearn 1.5.2 | `InconsistentVersionWarning` | Retreinar (já realizado) |

**Detalhes completos:** consultar `AGENT_CONTEXT.md`, seção 6.

---

## 7. PRÓXIMOS PASSOS

| Prioridade | Melhoria | Descrição |
|---|---|---|
| 1 | Corrigir data leakage | Mover a imputação para dentro do `ColumnTransformer`. |
| 2 | Migrar API para MLflow Registry | Utilizar `models:/Diabetes_RF@production`; atualmente a API carrega de `artifacts/`. |
| 3 | Alinhar threshold | Métricas em 0.5 versus API em 0.3. Recalcular métricas em 0.3 ou configurar threshold via request. |
| 4 | Adicionar testes | Criar testes com `pytest` para `preprocess_input`, `load_artifacts` e endpoint `/predict`. |
| 5 | Corrigir `index.html` | Resolver formulário aninhado, script fora do body e validação de história. |
| 6 | Remover duplicação | Eliminar a duplicação de `scaler_misto_data` em `scaler.py` e `scaler_misto.py`. |
| 7 | Monitoramento de drift | Consultar `monitoring/drift_decision.md`. |
| 8 | Avaliar SMOTE | Avaliar sua utilização como opção de produção; atualmente está apenas no notebook. |

---

**Versão:** 2.0 (padrão EAI_10)  
**Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
**Submódulo:** `Projetos/01_Diabetes_MLOps`  
**Última atualização:** Dezembro de 2026

---