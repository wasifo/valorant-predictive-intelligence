from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


CONFIG_DIR = Path(__file__).parent / "config"


@lru_cache(maxsize=1)
def load_stat_taxonomy() -> list[dict[str, Any]]:
    with (CONFIG_DIR / "stat_taxonomy.json").open("r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_metric_definitions() -> dict[str, dict[str, Any]]:
    with (CONFIG_DIR / "metric_definitions.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def taxonomy_by_id() -> dict[str, dict[str, Any]]:
    return {family["family_id"]: family for family in load_stat_taxonomy()}


def supported_metric_keys(*, family_id: str | None = None, supported_only: bool = True) -> list[str]:
    definitions = load_metric_definitions()
    keys = []
    for key, meta in definitions.items():
        if family_id and meta.get("family_id") != family_id:
            continue
        if supported_only and not meta.get("supported", False):
            continue
        keys.append(key)
    return keys


def metric_definition(metric_key: str) -> dict[str, Any]:
    return load_metric_definitions().get(metric_key, {})
