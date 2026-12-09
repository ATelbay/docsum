"""Backend API (FastAPI) и раздача веб-формы.

Запуск:  uvicorn docsum.api:app --host 127.0.0.1 --port 8000
Аутентификация: заголовок Authorization: Bearer <токен>. Демо-токены и роли заданы
в config/docsum.json -> users (в эксплуатации их заменяет корпоративный SSO).
Документ и результат видит только владелец и проверяющий (защита от BOLA: чужой ID -> 404).
Обработка идёт в фоне (очередь на ThreadPoolExecutor), интерфейс опрашивает статус задания.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config as config_mod
from . import extractor, monitoring, pipeline, review, rules
from .cache import LRUCache
from .export import to_docx
from .llm_client import make_client
from .telemetry import RequestLog

WEB = config_mod.ROOT / "web"
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


class ReviewIn(BaseModel):
    decision: str
    comment: str = ""
    edited: Optional[dict] = None


def create_app(cfg: dict | None = None, data_dir: str | Path | None = None, sync: bool = False,
               client_factory=None) -> FastAPI:
    cfg = cfg or config_mod.load()
    data = Path(data_dir or os.environ.get("DOCSUM_DATA", config_mod.ROOT / "data"))
    from .store import Store
    store = Store(data)
    log = RequestLog(data / cfg["monitoring"]["log_path"])
    cache = LRUCache(cfg["cache"]["capacity"], cfg["cache"]["ttl_s"]) if cfg["cache"]["enabled"] else None
    pool = ThreadPoolExecutor(max_workers=cfg["api"]["workers"])
    rate: dict = defaultdict(deque)
    rate_lock = threading.Lock()
    make = client_factory or (lambda name: make_client(name, cfg))

    app = FastAPI(title="DocSum API", version=cfg["app_version"])
    app.state.store, app.state.cache, app.state.cfg = store, cache, cfg

    @app.middleware("http")
    async def body_limit(request: Request, call_next):
        """Размер загрузки проверяется по Content-Length до чтения тела: без этого сервер сначала
        записал бы весь поток во временный файл и только потом вернул 413."""
        if request.method == "POST" and request.url.path == "/api/jobs":
            limit = cfg["limits"]["max_file_mb"] * 1024 * 1024 + 64 * 1024        # файл и поля формы
            cl = request.headers.get("content-length", "")
            if not cl.isdigit():
                return JSONResponse({"detail": "нужен заголовок Content-Length"}, status_code=411)
            if int(cl) > limit:
                return JSONResponse({"detail": f"файл больше {cfg['limits']['max_file_mb']} МБ"}, status_code=413)
        return await call_next(request)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["Content-Security-Policy"] = CSP
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    def user(authorization: str = Header(default="")) -> dict:
        token = authorization[7:] if authorization.startswith("Bearer ") else ""
        u = cfg["users"].get(token)
        if not u:
            raise HTTPException(401, "нужна аутентификация")
        return u

    def reviewer(u: dict = Depends(user)) -> dict:
        if u["role"] != "reviewer":
            raise HTTPException(403, "доступно только проверяющему")
        return u

    def own_job(job_id: str, u: dict) -> dict:
        job = store.get_job(job_id)
        if job is None or (job["owner"] != u["name"] and u["role"] != "reviewer"):
            raise HTTPException(404, "задание не найдено")       # не 403: не раскрываем, что ID существует
        return job

    def process(job_id, doc, task, question, model, owner):
        store.set_status(job_id, "running")
        if store.tokens_today(owner) >= cfg["api"]["daily_token_budget"]:    # повторно: задания идут параллельно
            store.finish_job(job_id, {"status": "rejected_input", "reason": "budget",
                                      "errors": ["исчерпан суточный бюджет токенов"], "review_required": False})
            return
        try:
            client = make(model)
            out = pipeline.run(doc["path"], client, task=task, question=question, cfg=cfg, cache=cache,
                               scope=owner, log=log, user=owner, request_id=job_id)
            store.finish_job(job_id, out.to_dict())
        except Exception as e:                                  # непредвиденная ошибка не должна «повесить» задание
            store.finish_job(job_id, {"status": "api_unavailable", "errors": [f"внутренняя ошибка: {type(e).__name__}"],
                                      "review_required": False})

    @app.get("/api/health")
    def health():
        return {"status": "ok", "versions": config_mod.versions(cfg), "models": list(cfg["llm"]["models"])}

    @app.get("/api/me")
    def me(u: dict = Depends(user)):
        return u

    @app.post("/api/jobs", status_code=202)
    async def submit(file: UploadFile = File(...), task: str = Form("summary"), question: str = Form(""),
                     model: str = Form(""), u: dict = Depends(user)):
        lim = cfg["limits"]
        model = model or cfg["llm"]["default"]
        if model not in cfg["llm"]["models"]:
            raise HTTPException(400, f"неизвестная модель: {model}")
        if task not in ("summary", "qa"):
            raise HTTPException(400, "task: summary или qa")
        if task == "qa" and not (0 < len(question.strip()) <= lim["max_question_chars"]):
            raise HTTPException(422, f"вопрос должен быть от 1 до {lim['max_question_chars']} символов")
        ext = Path(file.filename or "").suffix.lower()
        if ext not in lim["allowed_extensions"]:
            raise HTTPException(415, f"формат {ext or 'без расширения'} не поддерживается")
        now = time.time()
        with rate_lock:
            q = rate[u["name"]]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= cfg["api"]["rate_limit_per_minute"]:
                raise HTTPException(429, "слишком много запросов, повторите через минуту")
            q.append(now)
        if store.tokens_today(u["name"]) >= cfg["api"]["daily_token_budget"]:
            raise HTTPException(429, "исчерпан суточный бюджет токенов")
        max_bytes = lim["max_file_mb"] * 1024 * 1024
        body = await file.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise HTTPException(413, f"файл больше {lim['max_file_mb']} МБ")
        doc = store.add_document(u["name"], file.filename, ext, hashlib.sha256(body).hexdigest(), body)
        job_id = store.add_job(doc["id"], u["name"], task, question.strip() if task == "qa" else None, model)
        args = (job_id, doc, task, question.strip() or None, model, u["name"])
        if sync:
            process(*args)
        else:
            pool.submit(process, *args)
        return {"job_id": job_id, "doc_id": doc["id"]}

    def public(job):
        j = {k: job[k] for k in ("id", "task", "question", "model", "status", "review_state", "created", "finished",
                                 "outcome", "final", "owner")}
        d = store.get_document(job["doc_id"])
        j["filename"] = d["filename"] if d else None
        j["reasons"] = (job["outcome"] or {}).get("review_reasons") or []
        return j

    @app.get("/api/jobs")
    def jobs(u: dict = Depends(user)):
        rows = store.list_jobs(None if u["role"] == "reviewer" else u["name"])
        return [{k: v for k, v in public(r).items() if k not in ("outcome", "final")} for r in rows]

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str, u: dict = Depends(user)):
        j = public(own_job(job_id, u))
        j["reviews"] = store.reviews(job_id)
        return j

    @app.get("/api/jobs/{job_id}/source")
    def source(job_id: str, u: dict = Depends(user)):
        """Текст страниц в том виде, в каком его видела модель (после маскирования ПДн)."""
        job = own_job(job_id, u)
        doc = store.get_document(job["doc_id"])
        try:
            chunks = extractor.load(doc["path"], cfg["limits"], cfg["chunking"]).chunks
        except extractor.ExtractionError as e:
            raise HTTPException(422, str(e))
        return {str(p): rules.mask_pii(t) for p, t in extractor.pages_text(chunks).items()}

    @app.get("/api/review/queue")
    def queue(u: dict = Depends(reviewer)):
        return [{k: v for k, v in public(r).items() if k not in ("outcome", "final")}
                for r in store.list_jobs(review_state="pending")]

    @app.post("/api/jobs/{job_id}/review")
    def decide(job_id: str, body: ReviewIn, u: dict = Depends(reviewer)):
        job = own_job(job_id, u)
        doc = store.get_document(job["doc_id"])
        try:
            res = review.decide(store, job, doc, u["name"], body.decision, body.comment, body.edited,
                                data / "feedback.jsonl", cfg)
        except review.ReviewError as e:
            raise HTTPException(e.http_status, str(e))
        log.write({"event": "review", "decision": body.decision, "job_id": job_id, "user": u["name"]})
        return res

    @app.get("/api/jobs/{job_id}/export")
    def export(job_id: str, fmt: str = "json", u: dict = Depends(user)):
        job = own_job(job_id, u)
        if job["review_state"] in ("pending", "rejected"):
            raise HTTPException(409, "экспорт доступен после подтверждения проверяющим")
        final = job["final"] or (job["outcome"] or {}).get("result")
        if not final:
            raise HTTPException(409, "нет принятого результата")
        revs = store.reviews(job_id)
        note = (f"Сгенерировано AI; проверено: {revs[-1]['reviewer']} ({revs[-1]['decision']})" if revs
                else "Сгенерировано AI; обязательная проверка не требовалась, ответственность за использование — на пользователе")
        if fmt == "docx":
            return Response(to_docx(job, final, note), media_type=(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
                headers={"Content-Disposition": f'attachment; filename="docsum_{job_id}.docx"'})
        return JSONResponse({"job_id": job_id, "note": note, "result": final,
                             "versions": (job["outcome"] or {}).get("versions")})

    @app.get("/api/metrics")
    def metrics(u: dict = Depends(reviewer)):
        m = monitoring.summarize(monitoring.read_log(log.path), cfg["monitoring"]["thresholds"])
        m["cache"] = cache.stats() if cache else None
        return m

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


app = create_app() if os.environ.get("DOCSUM_NO_APP") != "1" else None
