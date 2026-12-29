FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUDIT_DB_PATH=/data/audit_log.duckdb

WORKDIR /app

# Install core package and gateway dependencies
COPY pyproject.toml README.md ./
COPY src ./src
COPY gateway ./gateway

RUN pip install --no-cache-dir . \
    fastapi \
    uvicorn \
    duckdb \
    opentelemetry-api \
    opentelemetry-sdk \
    opentelemetry-exporter-otlp-proto-http

RUN mkdir -p /data

EXPOSE 8000

CMD ["uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8000"]