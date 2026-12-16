# Scoring image for Cloud Run. The model bundle is baked in at build time (build/model), so each
# Cloud Run revision serves exactly one immutable, gate-approved model version.

# Base image via Google's Docker Hub mirror: no Docker Hub auth or pull-rate limits in CI / Cloud Build.
ARG BASE_IMAGE=mirror.gcr.io/library/python:3.12-slim

FROM ${BASE_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels ".[serve,gcp]"

FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 MODEL_DIR=/app/model WEB_CONCURRENCY=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 app
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels "churnops[serve,gcp]" && rm -rf /wheels
WORKDIR /app
COPY --chown=app:app build/model /app/model
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
CMD ["sh", "-c", "exec uvicorn churnops.serving.app:app_factory --factory --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY} --no-access-log"]
