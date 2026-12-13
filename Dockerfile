# Estágio 1: build da interface React (Vite)
FROM node:22-slim AS frontend

WORKDIR /frontend
COPY frontend/package*.json ./
# npm ci quando houver package-lock.json versionado (recomendado); senão, npm install
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY frontend ./
RUN npm run build

# Estágio 2: API FastAPI, que também serve o build da interface
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependências primeiro, para reaproveitar a camada quando só o código mudar
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY src ./src
COPY data ./data
COPY tests ./tests
COPY --from=frontend /frontend/dist ./frontend/dist

RUN useradd --create-home --uid 1000 assistente
USER assistente

# Chaves, modelo e ARQUITETURA_PADRAO vêm do ambiente: docker run --env-file .env ...
# Padrão: sobe a aplicação web na porta $PORT (definida pelo provedor de deploy) ou 8000.
# --proxy-headers faz o limite de requisições usar o IP real do cliente atrás do proxy do provedor.
# Testes:    docker run --rm <imagem> python -m pytest tests -q
# Benchmark: docker run --rm --env-file .env <imagem> python -m src.evals.benchmark
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
