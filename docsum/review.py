"""Human-in-the-Loop: решения проверяющего и обратная связь в эталонный набор.

Решения: approve — принять ответ модели как есть; edit — принять с исправлениями;
reject — отклонить (экспорт запрещён). Исправленный результат проверяется тем же валидатором:
расхождения с текстом не блокируют решение (последнее слово за человеком), но сохраняются
в истории как замечания. Все решения дописываются в feedback.jsonl: принятые и исправленные
результаты и отклонённые ответы модели с причиной — кандидаты в эталонный набор следующей версии
(цикл MLOps из практической работы 9). Задания, где документ не обработан (rejected_input,
api_unavailable), проверять нечего.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import extractor, validator

DECISIONS = {"approve": "approved", "edit": "edited", "reject": "rejected"}


class ReviewError(Exception):
    def __init__(self, message, http_status=409):
        super().__init__(message)
        self.http_status = http_status


def decide(store, job: dict, doc: dict, reviewer: str, decision: str, comment: str = "",
           edited: dict | None = None, feedback_path: str | Path | None = None, cfg: dict | None = None) -> dict:
    if decision not in DECISIONS:
        raise ReviewError("решение должно быть approve, edit или reject", 422)
    if job["review_state"] not in ("pending", "not_required"):
        raise ReviewError(f"задание уже проверено: {job['review_state']}")
    outcome = job.get("outcome") or {}
    if outcome.get("status") in ("rejected_input", "api_unavailable"):
        raise ReviewError(f"проверять нечего: документ не обработан ({outcome.get('status')})")
    notes: list = []
    final = None
    if decision == "approve":
        if outcome.get("status") != "ok" or not outcome.get("result"):
            raise ReviewError("нельзя принять без исправлений: ответ модели не прошёл проверку; используйте edit")
        final = outcome["result"]
    elif decision == "edit":
        if not isinstance(edited, dict):
            raise ReviewError("для edit нужен исправленный результат (JSON-объект)", 422)
        chunks = extractor.load(doc["path"], (cfg or {}).get("limits"), (cfg or {}).get("chunking")).chunks
        _, notes = validator.validate(json.dumps(edited, ensure_ascii=False), chunks, job["task"])
        final = edited
    elif not comment.strip():
        raise ReviewError("для reject укажите причину в комментарии", 422)
    state = DECISIONS[decision]
    store.add_review(job["id"], reviewer, decision, comment, edited, notes)
    store.set_review(job["id"], state, final)
    if feedback_path:
        p = Path(feedback_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rec = {"ts": time.time(), "job_id": job["id"], "doc_sha": doc["sha"], "task": job["task"],
               "decision": decision, "final": final, "versions": outcome.get("versions")}
        if decision == "reject":
            rec.update(comment=comment, model_output=outcome.get("result") or outcome.get("draft"))
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"review_state": state, "notes": notes}
