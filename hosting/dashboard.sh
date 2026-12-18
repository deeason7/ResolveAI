#!/bin/sh
set -eu
# Never derive a credential destination from a request's Host header.
case "${ENVIRONMENT:-production}" in
  development|test) url=http://127.0.0.1:7860 ;;
  *)
    # The provider may append a comma-separated custom domain.
    hosts=${HF_SPACE_HOST:-${SPACE_HOST:-}}
    host=${hosts%%,*}
    case "$host" in
      *[!a-z0-9.-]*|.*|*..*) exit 1 ;;
      *.hf.space) url=https://$host ;;
      *) echo "Missing or invalid Space hostname" >&2; exit 1 ;;
    esac
    ;;
esac
exec env -i PATH=/opt/dashboard/bin:/usr/bin:/bin HOME="$HOME" \
    ENVIRONMENT="${ENVIRONMENT:-production}" API_URL="$url" \
    DEMO_EMAIL="${DEMO_EMAIL:-demo@resolveai-demo.com}" \
    DEMO_PASSWORD="${DEMO_PASSWORD:-demo-resolveai-2026}" \
    /opt/dashboard/bin/streamlit run app.py --server.address=127.0.0.1 \
    --server.port=8501 --server.headless=true --browser.gatherUsageStats=false
