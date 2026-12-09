"""Загрузка конфигурации и сведения о версиях (код, промпт, правила, валидатор, модель)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "config" / "docsum.json"
_cache: dict = {}


def load(path: str | os.PathLike | None = None) -> dict:
    """Конфиг читается один раз; путь можно переопределить переменной DOCSUM_CONFIG."""
    p = Path(path or os.environ.get("DOCSUM_CONFIG") or DEFAULT_PATH)
    key = str(p.resolve())
    if key not in _cache:
        _cache[key] = json.loads(p.read_text(encoding="utf-8"))
    return copy.deepcopy(_cache[key])


def config_hash(cfg: dict) -> str:
    """Хеш параметров, влияющих на результат (без пользователей и порогов мониторинга)."""
    relevant = {k: cfg.get(k) for k in ("prompt_version", "rules_version", "validator_version",
                                        "chunking", "limits", "summary", "qa")}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:12]


def versions(cfg: dict, model_id: str | None = None) -> dict:
    return {
        "app": __version__,
        "prompt": cfg["prompt_version"],
        "rules": cfg["rules_version"],
        "validator": cfg["validator_version"],
        "config": config_hash(cfg),
        "model": model_id,
    }
