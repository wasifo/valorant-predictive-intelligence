#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml_dependencies import (  # noqa: E402
    MLDependencyError,
    ensure_entrypoint_runtime_environment,
    ensure_ml_dependencies_ready,
)


ensure_entrypoint_runtime_environment()


def main() -> int:
    try:
        report = ensure_ml_dependencies_ready()
    except MLDependencyError as exc:
        print("XGBoost dependency check failed", file=sys.stderr)
        print(str(exc), file=sys.stderr)
        print('If you are on macOS, install OpenMP with: brew install libomp', file=sys.stderr)
        return 1

    print("XGBoost loaded successfully")
    print(f"Python: {report['python_bits']}-bit")
    print(f"Virtualenv: {report['venv']}")
    print(f"XGBoost version: {report['xgboost_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
