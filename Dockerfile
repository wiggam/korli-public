# Multi-stage Dockerfile for Korli FastAPI application
FROM python:3.13-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONHASHSEED=random \
    PYTHONOPTIMIZE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc curl libpq-dev postgresql-client \
 && rm -rf /var/lib/apt/lists/*

FROM base AS builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

FROM base AS production

# Default PORT for DO App Platform is provided via env; fall back to 8080 locally
ENV PORT=8080

# Memory tuning (optional)
ENV MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    MALLOC_TOP_PAD_=131072 \
    MALLOC_MMAP_MAX_=65536

# Non-root user
RUN useradd -m -u 1000 appuser && mkdir -p /app && chown -R appuser:appuser /app
WORKDIR /app

# Bring in site-packages from builder
COPY --from=builder /root/.local /home/appuser/.local
ENV PATH="/home/appuser/.local/bin:${PATH}"

# App code
COPY --chown=appuser:appuser . .

USER appuser

# (Expose is informational; App Platform still uses $PORT)
EXPOSE 8080

# Healthcheck must also use $PORT
HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
  CMD sh -c "python - <<'PY'\nimport os,urllib.request,sys\np=os.getenv('PORT','8080')\nurl=f'http://127.0.0.1:{p}/health'\ntry:\n  urllib.request.urlopen(url, timeout=3)\nexcept Exception as e:\n  sys.exit(1)\nPY"

# Use sh -c so $PORT expands; bind uvicorn to it
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --no-access-log --loop auto"]
