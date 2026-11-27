#!/usr/bin/env bash
# PHASE 1 — run ONCE while online.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export OXE_TTL_DEFAULT=315360000   # 10 years
export OXE_TTL_MAX=315360000
export OXE_NEGATIVE_TTL=300
export OXE_CACHE_DIR="${OXE_CACHE_DIR:-$HOME/.cache/oxe}"

echo "[1/5] System packages (QEMU for exec-sandbox)"
if command -v apt >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y qemu-system python3-venv curl
fi
if command -v brew >/dev/null 2>&1; then
  brew install qemu
fi

echo "[2/5] Python virtualenv + deps"
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

echo "[3/5] Pre-download microVM images for offline use"
if command -v sbx >/dev/null 2>&1; then
  sbx prefetch || true
elif [[ -x .venv/bin/sbx ]]; then
  .venv/bin/sbx prefetch || true
else
  echo "  (sbx not on PATH yet — images will download on first sandbox run)"
fi

echo "[4/5] Local LLM (Ollama)"
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
ollama pull "${OLLAMA_MODEL:-llama3.2}"

echo "[5/5] Done."
echo "Next: edit scripts/queries.txt, then run:  bash scripts/ingest.sh"
