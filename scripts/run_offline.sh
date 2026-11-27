#!/usr/bin/env bash
# PHASE 2 — OFFLINE entry point.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export OXE_TTL_DEFAULT=315360000 OXE_TTL_MAX=315360000
export OXE_CACHE_DIR="${OXE_CACHE_DIR:-$HOME/.cache/oxe}"
export EXEC_SANDBOX_OFFLINE=1          # never fetch VM images at runtime
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

# Start oxe in background (cache-only once offline)
if command -v oxe >/dev/null 2>&1; then
  oxe >/tmp/oxe.log 2>&1 &
  OXE_PID=$!
  trap 'kill $OXE_PID 2>/dev/null || true' EXIT
  for i in $(seq 1 30); do
    curl -fs http://127.0.0.1:4479/health >/dev/null 2>&1 && break
    sleep 1
  done
else
  echo "[warn] oxe not on PATH — search will return empty until it is started"
fi

# Prefer the local venv
PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

exec "$PYTHON" "${ROOT}/agent.py" "$@"
