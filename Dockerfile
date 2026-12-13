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

RUN useradd --create-home --uid 1000 assistente
USER assistente

# Chaves e modelo vêm do ambiente: docker run --env-file .env ...
# Padrão: roda os testes. Para o benchmark: docker run --rm --env-file .env <imagem> -m src.evals.benchmark
ENTRYPOINT ["python"]
CMD ["-m", "pytest", "tests", "-q"]
