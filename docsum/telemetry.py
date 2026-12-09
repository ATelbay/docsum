"""Журнал запросов (JSONL) для аудита (требование N3) и мониторинга.

В журнал НЕ попадают текст документа, текст вопроса, имя файла и ответ модели: только хеши,
длины, статусы, версии, время по стадиям и токены. Это проверяется тестом
tests/test_security.py::test_log_has_no_document_text.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

_lock = threading.Lock()

ALLOWED = {"ts", "request_id", "user", "task", "doc_sha", "ext", "n_pages", "n_chunks", "n_chars",
           "question_len", "status", "reason", "attempts", "llm_calls", "cache_hit", "mode",
           "versions", "timings", "usage", "warnings", "injection_warning", "errors_kinds",
           "review_required", "review_reasons", "low_support", "quotes_verified", "items",
           "event", "decision", "job_id"}


class RequestLog:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict):
        rec = {k: v for k, v in record.items() if k in ALLOWED}
        rec.setdefault("ts", round(time.time(), 3))
        if not self.path:
            return rec
        line = json.dumps(rec, ensure_ascii=False)
        with _lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return rec


def error_kind(msg: str) -> str:
    """Тип ошибки валидации без содержимого (для журнала): сумма / дата / цитата / страница / формат."""
    m = msg.lower()
    for kind, key in (("injection", "инструкц"), ("amount", "сумма"), ("amount", "amounts"),
                      ("date", "дата"), ("date", "dates"), ("quote", "цитат"), ("page", "страниц"),
                      ("format", "json"), ("format", "нет поля"), ("format", "формат")):
        if key in m:
            return kind
    return "other"
