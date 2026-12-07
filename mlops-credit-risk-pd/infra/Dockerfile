# =============================================================================
# Imagem de serving do modelo CrediFlow PD
# Build (a partir da raiz do projeto):  docker build -f infra/Dockerfile -t creditflow-pd:1.0.0 .
# =============================================================================
FROM python:3.13-slim AS runtime

# Boas práticas: sem .pyc, logs sem buffer, pip sem cache.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Usuário não-root (princípio do menor privilégio).
RUN groupadd --system app && useradd --system --gid app --create-home app

# Dependências primeiro (melhor cache de camadas).
COPY infra/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Código e artefatos imutáveis do modelo.
COPY infra/app ./app
COPY artefatos/modelo_pd.joblib ./artefatos/modelo_pd.joblib
COPY artefatos/model_identity.json ./artefatos/model_identity.json

RUN chown -R app:app /app
USER app

EXPOSE 8000

# Healthcheck nativo do container.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# 1 worker por container: o escalonamento horizontal é feito pelo Kubernetes/HPA.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
