# Single-container image for a Hugging Face Space (Docker SDK).
#
# The API and hosted PostgreSQL job worker run under supervisord and restart
# independently. The multi-container topology for local / VM use lives in
# docker-compose.yml and docker-compose.prod.yml — this file is only for the
# free deployment, where Postgres/Redis/Qdrant/Neo4j are all managed elsewhere.
FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

# The gateway accepts traffic on 7860. Only the loopback gateway can
# forward client identities to Uvicorn. See hosting/nginx.conf.
ENV PORT=7860 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FORWARDED_ALLOW_IPS=127.0.0.1/32 \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# The lock selects CPU PyTorch on Linux. The space extra adds supervisord.
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --locked --no-install-project --extra space --no-cache

# Keep the dashboard dependency lock independent of the API environment.
RUN apt-get update && apt-get install -y --no-install-recommends nginx \
    && rm -rf /var/lib/apt/lists/*
COPY frontend/requirements.txt /dashboard/requirements.txt
RUN uv venv --no-cache --python /usr/local/bin/python3.11 /opt/dashboard \
    && uv pip sync --no-cache --no-build --strict --require-hashes \
        --python /opt/dashboard/bin/python /dashboard/requirements.txt
COPY frontend/ /dashboard/
COPY hosting/ /opt/hosting/

# Application code, then the process-supervisor config.
COPY backend/ ./
COPY supervisord.conf /etc/supervisor/supervisord.conf
ARG BUILD_REVISION
RUN if [ ! -f BUILD_REVISION ] && [ -n "$BUILD_REVISION" ]; then \
      printf '%s\n' "$BUILD_REVISION" > BUILD_REVISION; \
    fi

# HF Spaces run the container as a non-root uid 1000. Own the app dir and the
# model cache so sentence-transformers downloads and supervisor logs can write.
ENV JOB_WAKE_FILE=/home/appuser/.local/state/resolveai/jobs.pending
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p "$HF_HOME" "$(dirname "$JOB_WAKE_FILE")" \
    && chown -R appuser:appuser /app /home/appuser
USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -sf "http://localhost:${PORT}/api/v1/health" || exit 1

CMD ["supervisord", "-c", "/etc/supervisor/supervisord.conf"]
