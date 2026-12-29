FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY shared/ ./shared/
COPY Projetos/04_Assistente_Tecnico_IA/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Projetos/04_Assistente_Tecnico_IA/ ./

EXPOSE 5000
CMD ["python", "app.py"]