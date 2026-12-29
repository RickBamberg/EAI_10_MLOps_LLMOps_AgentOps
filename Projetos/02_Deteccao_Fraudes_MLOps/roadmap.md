# 🗺 Roadmap MLOps — Detecção de Fraudes

Este roadmap descreve a evolução do projeto do ponto de vista de **engenharia MLOps**, com foco em **DCV (Data, Concept & Versioning)**, rastreabilidade e tomada de decisão. Estado em 07/10/2026.

---

## 🟢 Fase 0 — Base Estável (concluída)

🎯 Preservar o conhecimento de ML já construído.

* [x] Projeto de ML clássico finalizado (v1)
* [x] Notebook validado com métricas offline
* [x] Projeto duplicado para contexto MLOps
* [x] README com visão DCV

📌 Resultado: **Concept C1 documentado**

---

## 🟢 Fase 1 — Versionamento de Dados (concluída, com ressalva)

🎯 Garantir rastreabilidade dos dados usados em cada modelo.

* [x] Versões lógicas dos dados (`data/raw/v1`, `v2`)
* [x] Metadados estatísticos de cada versão (`metadata.yaml`, `stats.yaml`)
* [x] Origem e período documentados
* [x] Decisão: `data/raw/v2` é **idêntico** (hash) à v1 e fica como está, como marcador de versão (apontar tudo para uma pasta só mexeria em muitos caminhos). O drift é demonstrado com tráfego sintético (`--cenario drift`)

📌 Conceito-chave: **nem sempre guardar os dados completos**

---

## 🟡 Fase 2 — Versionamento de Features (parcial)

🎯 Controlar a validade e a evolução das features.

* [x] Features versionadas por modelo: 24 agregadas (v1) e 12 estáveis (v2 e v3), em `src/features/` e na cadeia online (`monitoring/`)
* [x] Lista central das 12 features (`monitoring/features_config.py`)
* [x] Lição registrada: features que dependem do escopo do dataset geram drift artificial; features calculadas de outro jeito no treino e na API perdem desempenho (experimento v2 → v3)
* [ ] `feature_definitions.yaml` com definição e validade temporal de cada feature
* [ ] Unificar a duplicata `utils/features_config.py`

📌 Conceito-chave: feature também envelhece

---

## 🟢 Fase 3 — Monitoramento de Drift (concluída)

🎯 Detectar mudanças no comportamento dos dados.

* [x] Data drift por feature: PSI contínuo e discreto, mais teste KS
* [x] Prediction drift (média, taxa de fraude, faixas de risco, diagnóstico)
* [x] Monitoramento operacional (latência, volume)
* [x] Relatórios JSON versionados por modelo (`reports/` e `reports/v2/`)
* [x] Dashboards: Streamlit com seletor de versão e HTML estático
* [x] Gerador de tráfego com cenário de drift para validar o monitor
* [x] Variação com sinal no relatório, textos de limite corrigidos e aviso de amostra pequena (menos de 1000 predições)

📌 Conceito-chave: drift é esperado

---

## 🟢 Fase 4 — Retreinamento Controlado (concluída, sem automação)

🎯 Reagir ao drift de forma consciente.

* [x] Modelos v2 e v3 treinados e comparados com a v1 (por PR-AUC, não pelo limiar 0,5)
* [x] Relatório de decisão v2 → v3 medido (`doc/v2/desalinhamento_treino_vs_api.json`): PR-AUC 0,877 → 0,760 quando a API calcula features diferentes do treino
* [ ] Pipeline de retreinamento agendado
* [ ] Tratar o cold start de `valor_relativo_cliente` (exige retreino)

📌 Conceito-chave: nem todo drift exige retreinamento

---

## 🔵 Fase 5 — Serving alinhado ao treino (concluída)

🎯 Eliminar o desalinhamento entre treino e API.

* [x] API v3 com estado do cliente (`StateManager`)
* [x] Mesma função de features no treino e na API (`compute_online_features`)
* [x] Teste de replay: treino e API produzem resultados idênticos (`utils/test_replay_v3.py`)

📌 Conceito-chave: o que se mede no treino tem que ser o que roda em produção

---

## 🟣 Fase 6 — LLMOps (concluída, com melhorias abertas)

🎯 Explicar alertas de fraude em linguagem natural sem travar a API.

* [x] Gatilho na API v3 (prob ≥ 0,6), fila em disco e worker em processo separado
* [x] Prompt com contexto verificável: valor em múltiplos da mediana do treino, sinais do cliente, `step` como dia
* [x] Insights ligados ao log de predições pelo `request_id` (aba Insights LLM)
* [ ] Não marcar como processado o item que falhou por erro de API
* [ ] Renomear o título do insight para refletir que são sinais, não a atribuição do modelo
* [ ] Explicabilidade real com SHAP

📌 Conceito-chave: o LLM comenta, o modelo decide

---

## 🔴 Fase 7 — Registro, Governança e Entrega (em andamento)

🎯 Garantir explicabilidade, auditoria e execução repetível.

* [x] Decisões técnicas registradas (`AGENT_CONTEXT.md`, `README.md`)
* [x] Estrutura documentada e código legado separado (`PROJECT_STRUCTURE.md`, `legacy/`)
* [x] `model_info.yaml` e `closure.md` das três versões (v1 e v2 atualizados, v3 criados)
* [ ] Revisar `monitoring/drift_decision.md`
* [ ] `model_registry.md` com o histórico dos modelos e o rollback
* [x] `Dockerfile` e `requirements.txt` revisados e validados (build, APIs v2 e v3, replay e monitor no container)
* [x] Validações por scripts (`test_replay_v3.py`, `experimento_desalinhamento_v2.py`); testes com pytest descartados
* [ ] Tags Git `v1`, `v2`, `v3` e conferência do `.gitignore`
* [ ] CI/CD

📌 Conceito-chave: engenharia é memória

---

## ✅ Estado Final Esperado

✔ Capacidade de explicar **por que um modelo funcionou ou falhou**  
✔ Rastreabilidade completa de dados, features, modelos e relatórios  
✔ Portfólio alinhado com práticas reais de MLOps

> "Não é sobre ter o melhor modelo. É sobre saber quando e por que ele deixa de ser o melhor."
