# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.12.0 AS uv

FROM python:3.12.13-slim-bookworm AS builder
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

FROM python:3.12.13-slim-bookworm AS runtime
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN useradd --create-home --uid 10001 weather
COPY --from=builder --chown=weather:weather /app/.venv /app/.venv
COPY --chown=weather:weather alembic.ini ./
COPY --chown=weather:weather config ./config
COPY --chown=weather:weather migrations ./migrations
COPY --chown=weather:weather src ./src
USER weather
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=15s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2).read()"]
CMD ["uvicorn", "weather_platform.api.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM apache/airflow:3.3.0-python3.12 AS airflow
USER root
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/weather
COPY --chown=airflow:root pyproject.toml uv.lock README.md ./
COPY --chown=airflow:root src ./src
COPY --chown=airflow:root config ./config
COPY --chmod=755 docker/airflow/init.sh /usr/local/bin/weather-airflow-init
RUN --mount=type=cache,target=/root/.cache/uv \
    uv export --frozen --no-dev --no-emit-project --no-header -o /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt \
    && uv pip install --system --no-cache --no-deps .
USER airflow
ENV PYTHONPATH=/opt/weather/src
