#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PIP="$ROOT/.venv/bin/pip"
VENV_PYTHON="$ROOT/.venv/bin/python"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This repair script only runs on macOS."
  exit 0
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required to install libomp."
  exit 1
fi

if [[ ! -x "$VENV_PIP" || ! -x "$VENV_PYTHON" ]]; then
  echo "Expected the project virtualenv at $ROOT/.venv"
  exit 1
fi

cd "$ROOT"

brew install libomp

export DYLD_LIBRARY_PATH="$(brew --prefix libomp)/lib:${DYLD_LIBRARY_PATH:-}"

"$VENV_PIP" uninstall xgboost -y || true
"$VENV_PIP" install xgboost
"$VENV_PYTHON" scripts/check_ml_dependencies.py
