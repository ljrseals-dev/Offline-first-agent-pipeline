#!/usr/bin/env bash
# Seed the oxe cache while you still have network.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
QUERIES="${ROOT}/scripts/queries.txt"
export OXE_TTL_DEFAULT=315360000 OXE_TTL_MAX=315360000
export OXE_CACHE_DIR="${OXE_CACHE_DIR:-$HOME/.cache/oxe}"

if [[ ! -f "$QUERIES" ]]; then
  echo "Missing $QUERIES — create it with one search query per line."
  exit 1
fi

# Ensure oxe is running
if ! curl -fs http://127.0.0.1:4479/health >/dev/null 2>&1; then
  echo "Starting oxe..."
  if command -v oxe >/dev/null 2>&1; then
    oxe >/tmp/oxe-ingest.log 2>&1 &
  else
    echo "oxe not found. Install with:  uv tool install oxe   (or pip install oxe)"
    exit 1
  fi
  for i in $(seq 1 30); do
    curl -fs http://127.0.0.1:4479/health >/dev/null 2>&1 && break
    sleep 1
  done
fi

echo "Ingesting queries from $QUERIES"
while IFS= read -r q || [[ -n "$q" ]]; do
  [[ -z "$q" || "$q" =~ ^# ]] && continue
  echo "  → $q"
  curl -fsS -X POST http://127.0.0.1:4479/search \
    -H 'Content-Type: application/json' \
    -d "{\"query\": $(python3 -c "import json,sys; print(json.dumps(sys.argv[1]))" "$q"), \"numResults\": 5, \"contents\": {\"text\": true}}" \
    >/dev/null || echo "    (failed)"
done < "$QUERIES"

echo "Ingest complete. You may now disconnect and run scripts/run_offline.sh"
