"""Хранилище документов, заданий и решений проверяющих (SQLite).

В эксплуатации — защищённое хранилище компании с шифрованием (N2); в учебной версии —
локальный файл data/docsum.db. Файлы хранятся под случайными именами, исходное имя файла
хранится только в базе и не попадает в журнал.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, owner TEXT, filename TEXT, ext TEXT,
    sha TEXT, size INTEGER, path TEXT, created REAL);
CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, doc_id TEXT, owner TEXT, task TEXT, question TEXT,
    model TEXT, status TEXT, outcome TEXT, review_state TEXT, final TEXT, created REAL, finished REAL);
CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, reviewer TEXT,
    decision TEXT, comment TEXT, edited TEXT, notes TEXT, created REAL);
"""


class Store:
    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir)
        (self.dir / "uploads").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.dir / "docsum.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)

    def _exec(self, sql, args=()):
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur

    def _all(self, sql, args=()):
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    # документы
    def add_document(self, owner, filename, ext, sha, data: bytes) -> dict:
        doc_id = uuid.uuid4().hex
        path = self.dir / "uploads" / f"{doc_id}{ext}"
        path.write_bytes(data)
        self._exec("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?)",
                   (doc_id, owner, filename, ext, sha, len(data), str(path), time.time()))
        return self.get_document(doc_id)

    def get_document(self, doc_id):
        rows = self._all("SELECT * FROM documents WHERE id=?", (doc_id,))
        return rows[0] if rows else None

    # задания
    def add_job(self, doc_id, owner, task, question, model) -> str:
        job_id = uuid.uuid4().hex[:16]
        self._exec("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   (job_id, doc_id, owner, task, question, model, "queued", None, "none", None, time.time(), None))
        return job_id

    def finish_job(self, job_id, outcome: dict):
        state = "pending" if outcome.get("review_required") else "not_required"
        self._exec("UPDATE jobs SET status=?, outcome=?, review_state=?, finished=? WHERE id=?",
                   (outcome["status"], json.dumps(outcome, ensure_ascii=False), state, time.time(), job_id))

    def set_status(self, job_id, status):
        self._exec("UPDATE jobs SET status=? WHERE id=?", (status, job_id))

    def set_review(self, job_id, state, final: dict | None):
        self._exec("UPDATE jobs SET review_state=?, final=? WHERE id=?",
                   (state, json.dumps(final, ensure_ascii=False) if final is not None else None, job_id))

    @staticmethod
    def _decode(row):
        if row is None:
            return None
        for k in ("outcome", "final"):
            row[k] = json.loads(row[k]) if row.get(k) else None
        return row

    def get_job(self, job_id):
        rows = self._all("SELECT * FROM jobs WHERE id=?", (job_id,))
        return self._decode(rows[0]) if rows else None

    def list_jobs(self, owner=None, review_state=None, limit=100):
        sql, args = "SELECT * FROM jobs WHERE 1=1", []
        if owner:
            sql += " AND owner=?"; args.append(owner)
        if review_state:
            sql += " AND review_state=?"; args.append(review_state)
        sql += " ORDER BY created DESC LIMIT ?"; args.append(limit)
        return [self._decode(r) for r in self._all(sql, args)]

    def tokens_today(self, owner) -> int:
        start = time.time() - 86400
        total = 0
        for r in self._all("SELECT outcome FROM jobs WHERE owner=? AND created>? AND outcome IS NOT NULL",
                           (owner, start)):
            u = (json.loads(r["outcome"]) or {}).get("usage") or {}
            total += int(u.get("input_tokens") or 0) + int(u.get("output_tokens") or 0)
        return total

    # решения проверяющих
    def add_review(self, job_id, reviewer, decision, comment, edited, notes):
        self._exec("INSERT INTO reviews (job_id, reviewer, decision, comment, edited, notes, created) "
                   "VALUES (?,?,?,?,?,?,?)",
                   (job_id, reviewer, decision, comment,
                    json.dumps(edited, ensure_ascii=False) if edited is not None else None,
                    json.dumps(notes, ensure_ascii=False), time.time()))

    def reviews(self, job_id):
        rows = self._all("SELECT * FROM reviews WHERE job_id=? ORDER BY id", (job_id,))
        for r in rows:
            r["edited"] = json.loads(r["edited"]) if r["edited"] else None
            r["notes"] = json.loads(r["notes"]) if r["notes"] else []
        return rows
