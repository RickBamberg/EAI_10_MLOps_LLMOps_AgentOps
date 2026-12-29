FROM python:3.11-slim

WORKDIR /app

# Build context = raiz do EAI_10:
#   docker build -f Projetos/03_Sistema_Recomendacao_MLOps/docker/Dockerfile -t rec-mlops EAI_10_MLOps_LLMOps_AgentOps/

COPY shared/ ./shared/
COPY Projetos/03_Sistema_Recomendacao_MLOps/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Projetos/03_Sistema_Recomendacao_MLOps/ ./

# data/DBVendas.db e .env NÃO entram na imagem — montar no run:
#   -v ".../03_.../data:/app/data" --env-file ".../EAI_10_.../.env"
# (ou COPY data/DBVendas.db no build se preferir self-contained)

EXPOSE 8000

# api.app = agregador (v1+v2+v3); alternativa: api.v3.main_api:app
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]