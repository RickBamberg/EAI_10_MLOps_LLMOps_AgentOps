FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    APP_MODULE=src.api.v3.main:app

# Dependências do sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Dependências Python (camada em cache enquanto o requirements.txt não mudar)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Fuso horário: o container usa UTC; passe -e TZ=America/Bahia para o horário local
RUN apt-get update && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

# Código e artefatos. Logs e relatórios ficam fora da imagem (use volumes)
COPY src ./src
COPY monitoring ./monitoring
COPY artifacts ./artifacts
RUN mkdir -p monitoring/logs monitoring/reports/v2

EXPOSE 8000

# API v3 por padrão. Para a v2: docker run -e APP_MODULE=src.api.v2.main:app ...
# O "exec" faz o uvicorn ser o processo principal (recebe o sinal de parada).
CMD ["sh", "-c", "exec uvicorn ${APP_MODULE} --host 0.0.0.0 --port ${PORT}"]
