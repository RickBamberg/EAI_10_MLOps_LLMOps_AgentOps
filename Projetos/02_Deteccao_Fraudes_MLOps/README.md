## 💳 02_Deteccao_Fraudes_MLOps — Fraude com MLOps

Projeto de portfólio de **detecção de fraude em transações bancárias**, utilizando o dataset sintético BankSim, com foco em engenharia MLOps.

O projeto contempla três versões do modelo (v1 histórica, v2 referência e v3 produção), API stateful, monitoramento de drift, dashboards (HTML + Streamlit) e uma camada LLM que comenta os alertas.

A pergunta que guia o projeto:

**O que muda entre o treino e a produção, e como medir isso?**

A evolução da v2 para a v3 responde com um experimento medido: o mesmo modelo perde aproximadamente 12 pontos de PR-AUC quando a API calcula as features de maneira diferente do treinamento.

---

## 1. Pitch

Detectar fraude em **594.643 transações** (7.200 fraudes / 1,21%) com Random Forest sobre 12 features comportamentais calculadas com o histórico do cliente.

A v3 elimina o desalinhamento treino x API, identificado na v2 stateless (PR-AUC 0,877 → 0,760), utilizando a mesma função de cálculo de features no treinamento e na API, com estado em memória (`StateManager`).

O projeto inclui:

- Monitoramento por PSI, KS, prediction drift e latência.
- Dashboards para acompanhamento dos resultados.
- Insights em linguagem natural (DeepSeek) para alertas com probabilidade ≥ 0,6.

---

## 2. O que você vai ver

### Componentes do projeto

| Componente | Arquivo | O que faz |
|---|---|---|
| Treino v2 | `src/models/v2/train.py` | RF `max_depth=15`, `min_samples_leaf=5`; simulação online; MLflow + baseline + referência |
| Treino v3 | `src/training/train_v3.py` | RF `max_depth=10`; mesma simulação; MLflow + baseline + referência |
| Features (treino/API) | `monitoring/features_config.py`, `online_features.py`, `state_manager.py` | As 12 features estáveis e o estado do cliente (mesma lógica no treino e na API) |
| Features v2 stateless | `src/features/v2/build_features_api.py` | Aproximações sem histórico (limitação conhecida da v2) |
| API v2 | `src/api/v2/` | FastAPI stateless, porta 8001 |
| API v3 | `src/api/v3/` | FastAPI stateful, porta 8000; gatilho LLM (prob ≥ 0,6) |
| Monitor | `monitoring/monitor.py` | PSI (contínuo/discreto), KS, prediction drift, latência, relatórios JSON |
| Dashboards | `monitoring/dashboard/` | Streamlit (`dashboard_app.py`) + HTML estático (`generate_dashboard.py`) |
| LLM | `src/llm/` | `deepseek_client.py`, `llm_queue.py`, `llm_worker.py` (fila em disco + worker) |
| Validação | `utils/` | `test_replay_v3.py`, `experimento_desalinhamento_v2.py`, `gerar_trafego.py` |
| Docker | `Dockerfile` | `python:3.11-slim`; v3 padrão, v2 via `APP_MODULE` |
| Histórico v1 | `notebooks/`, `doc/v1/`, `_legacy/v1/` | Notebook + closure/model_info visíveis; código isolado |

### As três versões

| Característica | v1 (histórico) | v2 (referência) | v3 (produção) |
|---|---|---|---|
| Features | 24 agregadas (leakage) | 12 estáveis (histórico do cliente) | 12 estáveis (idem) |
| API | Batch-only | Stateless (aproximada) | Stateful (mesma função do treino) |
| Métricas (retreino, limiar 0,5) | ROC-AUC ~0,998 (inflado) | P 0,9264 / R 0,6903 / F1 0,7911 / ROC-AUC 0,9961 / PR-AUC 0,8774 | P 0,9166 / R 0,6868 / F1 0,7852 / ROC-AUC 0,9962 / PR-AUC 0,8768 |

---

## 3. Setup

### Ambiente

```powershell
conda activate esp_ai

cd EAI_10_MLOps_LLMOps_AgentOps\Projetos\02_Deteccao_Fraudes_MLOps

# Dependências completas (treino, dashboards, LLM)
pip install -r requirements-dev.txt
```

### Requisitos

- Python 3.11
- MLflow ≥ 3.0
- scikit-learn ≥ 1.5 (retreinado em 1.9)
- SciPy ≥ 1.16
- Pydantic ≥ 2
- FastAPI
- Streamlit/Altair (dashboards)
- OpenAI/python-dotenv (LLM)

### Variáveis de ambiente

Arquivo `.env` na raiz do projeto `02` ou na raiz do EAI_10:

```env
DEEPSEEK_API_KEY=...
```

A chave é opcional e necessária somente para a camada LLM.

### Dependência específica do Windows/conda

Instalar `pyarrow` via conda-forge, não via pip, para evitar conflito de DLL no Streamlit:

```powershell
conda install -n esp_ai -c conda-forge --strict-channel-priority pyarrow
```

---

## 4. Como usar

### 4.1 Treinar (retreino)

```powershell
python -m src.models.v2.train   # ~5–15 min (simula 594k transações online)

python -m src.training.train_v3 # ~5–15 min
```

Gera:

- Em `artifacts/model_v2/` e `artifacts/model_v3/`:
  - `model_vX.pkl`
  - `encoders_vX.pkl`
  - `reference_features_vX.csv`
- Baselines em `monitoring/baseline/baseline_vX.json`.
- Runs no `mlruns/`, nos experiments:
  - `Fraud_Detection_v2_local`
  - `Fraud_Detection_v3_local`

### 4.2 Subir as APIs

**Terminal 1 — v3 (produção):**

```powershell
uvicorn src.api.v3.main:app
```

Documentação:

`http://127.0.0.1:8000/docs`

**Terminal 2 — v2 (opcional, em paralelo):**

```powershell
uvicorn src.api.v2.main:app --port 8001
```

Documentação:

`http://127.0.0.1:8001/docs`

### 4.3 Predizer (1 transação)

Exemplo utilizando PowerShell:

```powershell
$body = @{
    step = 10; amount = 950.0; customer = "C123"; merchant = "M456"
    category = "es_food"; gender = "F"; age = 3
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -Body $body -ContentType "application/json"
```

**Resposta:**

```json
{
    "request_id": "...",
    "fraud_probability": 0.0,
    "fraud_prediction": 0,
    "model_version": "v3",
    "latency_ms": 0.0
}
```

A v3 guarda o estado do cliente em memória. Para repetir testes, utilize clientes novos ou reinicie a API.

### 4.4 Validar (replay)

```powershell
python -m utils.test_replay_v3
```

**Resultado esperado:**

- 20 transações × 12 features idênticas.
- Probabilidades idênticas (20 transações).

### 4.5 Gerar tráfego + monitorar

**Tráfego normal:**

```powershell
python -m utils.gerar_trafego --model v3 --clientes 20

python -m monitoring.monitor --model v3 --window 1
```

**Drift sintético (valida a detecção):**

```powershell
python -m utils.gerar_trafego --model v3 --clientes 20 --cenario drift

python -m monitoring.monitor --model v3 --window 1
```

O `gerar_trafego` arquiva o `prediction_log.csv` anterior antes de cada lote.

### 4.6 Dashboards

**HTML estático do relatório mais recente:**

```powershell
python -m monitoring.dashboard.generate_dashboard --model v3
```

Resultado:

`monitoring/reports/dashboard_v3.html`

**Streamlit (6 abas; seletor v2/v3):**

```powershell
streamlit run monitoring/dashboard/dashboard_app.py
```

### 4.7 LLM (opcional, requer `DEEPSEEK_API_KEY`)

Com a API v3 no ar, executar em um terminal separado:

```powershell
python src/llm/llm_worker.py
```

### 4.8 Experimento v2 → v3 (opcional)

```powershell
python -m utils.experimento_desalinhamento_v2
```

Reproduz o desalinhamento (PR-AUC 0,877 → 0,760) e regrava:

`doc/v2/desalinhamento_treino_vs_api.json`

### 4.9 MLflow UI

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"

mlflow ui --backend-store-uri ./mlruns
```

Acessar:

`http://127.0.0.1:5000`

### 4.10 Docker

**Build da imagem:**

```powershell
docker build -t fraude-mlops .
```

**Executar v3 (padrão):**

```powershell
docker run --rm -p 8000:8000 -v "${PWD}/monitoring/logs:/app/monitoring/logs" fraude-mlops
```

**Executar v2:**

```powershell
docker run --rm -p 8001:8000 -e APP_MODULE=src.api.v2.main:app -v "${PWD}/monitoring/logs:/app/monitoring/logs" fraude-mlops
```

---

## 5. Resultados validados

**Referência:** dezembro/2026, retreino no ambiente `esp_ai`.

### Dataset e divisão

- Dataset: BankSim.
- Total: 594.643 transações.
- Fraudes: 7.200 (1,21%).
- Split: 80/20 estratificado (`random_state=42`).
- Teste: 118.929 transações (1.440 fraudes).

### Métricas dos modelos

Limiar 0,5, utilizando features do treino.

| Versão | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| v2 | 0,9264 | 0,6903 | 0,7911 | 0,9961 | 0,8774 |
| v3 | 0,9166 | 0,6868 | 0,7852 | 0,9962 | 0,8768 |

v2 reproduziu exatamente os números originais (`sklearn 1.5.2`).

v3 variou levemente (original: 0,910 / 0,692 / 0,786 / 0,9965 / 0,8815) devido ao retreino em `sklearn 1.9.1`.

### Desalinhamento da v2

Features da API stateless — dados registrados em `doc/v2/desalinhamento_treino_vs_api.json`.

| Métrica | Resultado |
|---|---:|
| ROC-AUC | 0,9829 |
| PR-AUC | 0,7602 |
| Precision | 0,780 |
| Recall | 0,667 |
| F1 | 0,719 |
| FPs | ~3,4× maiores |

### Validação da v3

**Replay:**

- 20 transações × 12 features idênticas.
- Probabilidades idênticas.

**Tráfego normal:**

- 20 clientes.
- 2.714 requisições.
- 0 erros.
- Latência mediana: 106 ms.
- Latência P95: 160 ms.
- Latência máxima: 472 ms.

**Monitor v3 (`--window 1`):**

- PSI das features por transação ≤ 0,008.
- `age` PSI 0,839 (atributo do cliente, esperado).
- Prediction drift estável:
  - Probabilidade média −19,4%.
  - Taxa de fraude predita −30,3%.

**Métricas vs. rótulo no lote:**

Limiar 0,5, com resultados otimistas por incluir linhas de treino.

| Métrica | Resultado |
|---|---:|
| ROC-AUC | 0,9989 |
| PR-AUC | 0,9238 |
| Precision | 1,000 |
| Recall | 0,654 |
| F1 | 0,791 |

---

## 6. Armadilhas conhecidas

| Armadilha | Sintoma | Correção |
|---|---|---|
| MLflow 3.13+ file store em manutenção | `MlflowException: ... maintenance mode` | `os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"` no script e `$env:MLFLOW_ALLOW_FILE_STORE = "true"` para o MLflow UI |
| MLflow 3.x skops recusa Tree | `UntrustedTypesFoundException: ['sklearn.tree._tree.Tree']` | `serialization_format="pickle"` no `log_model` |
| `mlruns/` com path de outra máquina | `PermissionError: ... 'C:\Users\...'` | Apagar `mlruns/` e recriar; tracking URI absoluto |
| Pydantic v2 mistura Config + model_config | `PydanticUserError: config-both` | Usar somente `model_config = ConfigDict(...)` |
| `.dict()` no `llm_queue` | Warning/deprecation | `model_dump()` com fallback |
| Paths `C:/Users/pcwin/...` | `.env` não encontrado; mensagem de erro errada | Remover paths antigos; `.env` na raiz do 02 ou do EAI_10 |
| `ConnectionRefusedError` no replay/tráfego | API não está no ar | Executar uvicorn em outro terminal; não clicar na janela do uvicorn (QuickEdit) |
| pyarrow DLL no Streamlit | `ImportError: DLL load failed` | Remover pip + conda e reinstalar via conda-forge |
| Cold start | `fraud_probability` alta na primeira transação | Documentado; tratar exige retreinar |
| `age`/`gender_encoded` PSI crítico | Alerta no monitor com 20 clientes | Atributos do cliente; HTML rebaixa para ATENÇÃO |
| `data/raw/v2` idêntico à v1 | Drift não está nos dados | `gerar_trafego --cenario drift`; `drift_decision.md` reescrito |
| `mesma_localizacao` constante | PSI ignorado | Esperado (CEPs únicos) |
| Métricas do `gerar_trafego` otimistas | Incluem linhas de treino | Comparar versões no mesmo lote; não representam generalização |
| v2 stateless | PSI 12 em `qtd_transacoes` no tráfego normal | É o desalinhamento; utilizar v3 |
| Duas APIs na mesma porta | Erro 10048 | v3 = 8000; v2 = 8001 |
| Container grava UTC | Timestamp diferente | `-e TZ=America/Bahia` ou manter API/monitor do mesmo lado |

**Detalhes completos:** consultar `AGENT_CONTEXT.md`, seção 6.

---

## 7. Próximos passos

- [ ] Tratar o cold start de `valor_relativo_cliente` (exige retreino).
- [ ] Implementar explicabilidade real com SHAP (o insight LLM é leitura de sinais, não atribuição do modelo).
- [ ] Criar pipeline de retreinamento agendado (CI/CD).
- [ ] Não marcar como processado o item do LLM que falhou por erro de API.
- [ ] Renomear o título do insight de "Por que o modelo suspeitou" para "Sinais observados", evitando sugerir atribuição.
- [ ] Criar `model_registry.md` com histórico/rollback (hoje o Registry não é usado).
- [ ] Criar tags Git v1, v2 e v3.

---

**Versão:** 2.0 (padrão EAI_10)  
**Módulo pai:** `EAI_10_MLOps_LLMOps_AgentOps`  
**Submódulo:** `Projetos/02_Deteccao_Fraudes_MLOps`  
**Última atualização:** Dezembro de 2026

---