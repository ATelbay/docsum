"""Манифест версии (что именно выпущено): хеши кода, конфигурации, эталонного набора и промпта,
версии библиотек и ссылки на результаты оценки. python scripts/manifest.py -> results/manifest.json

В учебной версии хеши заменяют DVC и MLflow из плана практической работы 9: тот же принцип
(у каждой версии сервиса — точная версия данных, промпта и модели), но без отдельных сервисов.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docsum import config, prompt_builder  # noqa: E402


def sha(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def main():
    cfg = config.load()
    libs = {}
    for name in ("fastapi", "uvicorn", "python-docx", "pypdf", "pytest", "reportlab"):
        try:
            libs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            libs[name] = None
    evals = {}
    for f in sorted((ROOT / "results").glob("eval_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        evals[f.stem] = {"date": d.get("date"), "versions": d.get("versions"), "rescored": d.get("rescored", False)}
    m = {
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "versions": config.versions(cfg),
        "prompt_fingerprint": prompt_builder.prompt_fingerprint(),
        "code_sha": sha(list((ROOT / "docsum").glob("*.py"))),
        "web_sha": sha(list((ROOT / "web").glob("*"))),
        "config_sha": sha([ROOT / "config" / "docsum.json"]),
        "golden_sha": sha([ROOT / "evaluation" / "golden.json"] + list((ROOT / "evaluation" / "docs").glob("*"))),
        "models": {k: v.get("model") for k, v in cfg["llm"]["models"].items()},
        "python": platform.python_version(), "libraries": libs, "evaluations": evals,
    }
    (ROOT / "results" / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(m, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
