FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d AS base

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /bin/uv
# Compose mounts the source tree at /app. Keep runtime packages outside it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH

# Install system deps needed by some Python packages (e.g. psycopg2 build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-cache

# App code
COPY . .

# Non-root user
RUN useradd --create-home appuser
# Opt in to the teacher SDK for one-off labeling jobs only.
FROM base AS labeling
RUN uv sync --locked --no-install-project --extra labeling --no-cache
USER appuser
CMD ["python", "/fine_tuning/01_prepare_labels.py", "--help"]

FROM base AS api
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -sf http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
