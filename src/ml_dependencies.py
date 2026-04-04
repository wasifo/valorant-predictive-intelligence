"""
Shared ML dependency checks for XGBoost and its macOS OpenMP runtime.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REEXEC_ENV_VAR = "VAL_INTEL_DYLD_REEXEC"
VENV_REEXEC_ENV_VAR = "VAL_INTEL_VENV_REEXEC"
MIN_XGBOOST_VERSION = (2, 0)


class MLDependencyError(RuntimeError):
    """Raised when the local ML runtime cannot safely load XGBoost."""


def project_venv_path() -> Path:
    return PROJECT_ROOT / ".venv"


def is_macos() -> bool:
    return platform.system() == "Darwin"


def is_python_64bit() -> bool:
    return struct.calcsize("P") * 8 == 64


def active_virtualenv_path() -> Path | None:
    env_path = os.environ.get("VIRTUAL_ENV")
    if env_path:
        return Path(env_path).resolve()

    prefix = Path(sys.prefix).resolve()
    base_prefix = Path(getattr(sys, "base_prefix", sys.prefix)).resolve()
    if prefix != base_prefix:
        return prefix

    return None


def is_running_in_project_venv() -> bool:
    active = active_virtualenv_path()
    if active is None:
        return False
    return active == project_venv_path().resolve()


def xgboost_version_tuple(version: str) -> tuple[int, ...]:
    parts = [int(part) for part in re.findall(r"\d+", version)]
    return tuple(parts)


def libomp_lib_dir() -> Path | None:
    if not is_macos():
        return None

    brew = shutil.which("brew")
    if not brew:
        return None

    result = subprocess.run(
        [brew, "--prefix", "libomp"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None

    lib_dir = Path(result.stdout.strip()) / "lib"
    return lib_dir if lib_dir.exists() else None


def prepend_library_path(lib_dir: Path, current_value: str = "") -> str:
    lib_str = str(lib_dir)
    parts = [part for part in current_value.split(":") if part]
    if lib_str in parts:
        return ":".join(parts)
    return ":".join([lib_str, *parts])


def _entrypoint_exec_argv() -> list[str]:
    original_argv = list(getattr(sys, "orig_argv", []))
    if len(original_argv) >= 2 and Path(original_argv[0]).name.startswith("python"):
        return original_argv
    return [sys.executable, *sys.argv]


def ensure_entrypoint_runtime_environment() -> None:
    """
    Re-exec direct Python entrypoints with Homebrew's libomp path on macOS.

    Call this only from scripts launched with `python script.py ...`.
    """
    exec_argv = _entrypoint_exec_argv()

    venv_python = project_venv_path() / "bin" / "python"
    if (
        not is_running_in_project_venv()
        and venv_python.exists()
        and not os.environ.get(VENV_REEXEC_ENV_VAR)
    ):
        env = os.environ.copy()
        env["VIRTUAL_ENV"] = str(project_venv_path())
        env["PATH"] = f"{project_venv_path() / 'bin'}:{env.get('PATH', '')}"
        env[VENV_REEXEC_ENV_VAR] = "1"
        exec_argv[0] = str(venv_python)
        os.execve(str(venv_python), exec_argv, env)

    lib_dir = libomp_lib_dir()
    if lib_dir is None:
        return

    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    updated = prepend_library_path(lib_dir, current)
    if updated == current or os.environ.get(REEXEC_ENV_VAR):
        os.environ["DYLD_LIBRARY_PATH"] = updated
        return

    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = updated
    env[REEXEC_ENV_VAR] = "1"
    os.execve(sys.executable, exec_argv, env)


def build_import_failure_message(exc: Exception, preflight_issues: list[str] | None = None) -> str:
    lines = list(preflight_issues or [])
    lines.append(f"XGBoost import failed: {exc}")

    text = str(exc).lower()
    if is_macos() and ("libomp" in text or "libxgboost" in text):
        lines.append(
            "On macOS, XGBoost needs Homebrew's OpenMP runtime (`libomp`)."
        )
        lines.append("Install it with: brew install libomp")
        lines.append(
            'Then ensure the loader can see it: export DYLD_LIBRARY_PATH="$(brew --prefix libomp)/lib:$DYLD_LIBRARY_PATH"'
        )
        lines.append("After that, reinstall XGBoost inside .venv.")
        lines.append("You can automate the repair with: scripts/fix_xgboost_macos.sh")

    return "\n".join(lines)


def ensure_ml_dependencies_ready() -> dict[str, Any]:
    """
    Validate the local runtime before any training or prediction step runs.
    """
    issues: list[str] = []

    if not is_python_64bit():
        issues.append("Python must be 64-bit to load XGBoost correctly.")

    if not is_running_in_project_venv():
        issues.append(
            f"Activate the project virtualenv first: source {project_venv_path() / 'bin' / 'activate'}"
        )

    try:
        import xgboost as xgb
    except Exception as exc:  # pragma: no cover - exercised through script/runtime
        raise MLDependencyError(build_import_failure_message(exc, issues)) from exc

    version = getattr(xgb, "__version__", "0")
    if xgboost_version_tuple(version) < MIN_XGBOOST_VERSION:
        issues.append(
            f"XGBoost >= {MIN_XGBOOST_VERSION[0]}.{MIN_XGBOOST_VERSION[1]} is required, found {version}."
        )

    if issues:
        raise MLDependencyError("\n".join(issues))

    return {
        "python_bits": struct.calcsize("P") * 8,
        "python_executable": sys.executable,
        "venv": str(active_virtualenv_path()),
        "xgboost_version": version,
    }
