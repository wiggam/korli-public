# Multi-stage Dockerfile for Korli FastAPI application
# Optimized for 1 worker per container (1GB RAM, 1 shared vCPU)
# Designed to run multiple containers behind a load balancer

# Stage 1: Base image with Python 3.13
FROM python:3.13-slim AS base

# Set environment variables for Python optimization
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONHASHSEED=random \
    PYTHONOPTIMIZE=1

# Install minimal system dependencies
# libpq-dev and postgresql-client are required for psycopg (PostgreSQL adapter)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    curl \
    libpq-dev \
    postgresql-client \
    && rm -rf /var/lib/apt/lists/*

# Stage 2: Build stage - install Python dependencies
FROM base AS builder

WORKDIR /build

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Stage 3: Production stage
FROM base AS production

# Create non-root user for security
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app && \
    chown -R appuser:appuser /app

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /root/.local /home/appuser/.local

# Copy application code
COPY --chown=appuser:appuser . .

# Set PATH to include user's local bin directory
ENV PATH=/home/appuser/.local/bin:$PATH

# Python memory optimization for 1GB container
# These settings help manage memory more efficiently
ENV MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    MALLOC_TOP_PAD_=131072 \
    MALLOC_MMAP_MAX_=65536

# Switch to non-root user
USER appuser

# Expose port (default 8000, configurable via PORT env var)
EXPOSE 8000

# Health check using the existing /health endpoint
# More frequent checks for better container orchestration
HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run uvicorn as single process (no --workers flag)
# Single process is optimal for async FastAPI - handles many concurrent requests
# With 2 containers behind a load balancer, you get high availability + load distribution
# 
# Uvicorn settings optimized for 1GB RAM:
# - --no-access-log: Reduces memory usage (logs handled by platform)
# - --loop uvloop: Faster event loop (if available, falls back to asyncio)
# - Single process: More efficient for async workloads than multiple workers
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--loop", "auto"]

