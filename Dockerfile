FROM node:22-alpine AS ui-builder
WORKDIR /ui
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend ./
RUN npm run build

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AEGIS_LEDGER_PATH=/tmp/aegis_ledger.db

WORKDIR /app

RUN groupadd --system --gid 10001 aegis \
    && useradd --system --uid 10001 --gid aegis --no-create-home aegis

COPY pyproject.toml README.md ./
COPY src ./src
COPY --from=ui-builder /ui/dist ./frontend/dist

RUN pip install --no-cache-dir -e . \
    && chown -R aegis:aegis /app

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn aegis_trust.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
