FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /bin/uv
ENV UV_PYTHON_DOWNLOADS=never PATH=/opt/dashboard/bin:$PATH

COPY requirements.txt .
RUN uv venv --no-cache --python /usr/local/bin/python3.11 /opt/dashboard \
    && uv pip sync --no-cache --no-build --strict --require-hashes \
        --python /opt/dashboard/bin/python requirements.txt

COPY . .

# Non-root user
RUN useradd --create-home appuser
USER appuser

ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# slim images ship no curl; probe the health endpoint with the stdlib instead
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
