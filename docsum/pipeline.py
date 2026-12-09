"""Оркестрация: Extractor -> (Retrieval) -> Prompt Builder -> LLM Client -> Result Validator.

СРМ 2 добавляет к конвейеру СРМ 1:
* кэш принятых ответов (ключ учитывает владельца, файл, вопрос, модель и версии);
* выбор фрагментов для вопроса (BM25) и map-reduce для длинных документов;
* таблицу доказательств (explain) и правила обязательной проверки человеком;
* время по стадиям, токены и стоимость; запись в журнал без текста документа.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import threading
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import config as config_mod
from . import extractor, prompt_builder, retrieval, rules, validator
from .llm_client import LLMError, call_with_retry_meta, model_id
from .telemetry import RequestLog, error_kind

NOTE = "Сгенерировано AI, требует проверки человеком"


@dataclass
class Outcome:
    status: str                     # ok | needs_manual_review | rejected_input | api_unavailable
    result: Optional[dict] = None
    errors: list = field(default_factory=list)
    attempts: int = 0
    warnings: list = field(default_factory=list)
    note: str = NOTE
    reason: str = ""                # код причины отказа (rejected_input) или пусто
    evidence: list = field(default_factory=list)
    review_required: bool = False
    review_reasons: list = field(default_factory=list)
    draft: Optional[dict] = None    # последний отклонённый ответ модели — для проверяющего
    versions: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    rejected_attempts: list = field(default_factory=list)   # ошибки валидатора по отклонённым попыткам
    cache_hit: bool = False
    mode: str = ""
    doc: dict = field(default_factory=dict)
    request_id: str = ""

    def to_dict(self):
        return dataclasses.asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


class _Usage:
    def __init__(self):
        self.calls, self.input_tokens, self.output_tokens, self.cost, self.retries = 0, 0, 0, 0.0, 0
        self.cached_input_tokens, self.cache_write_input_tokens = 0, 0
        self.cost_known, self.llm_s = True, 0.0
        self._lock = threading.Lock()
        self.rejections: list = []

    def add(self, meta, dt):
        with self._lock:
            self._add(meta, dt)

    def reject(self, errors):
        with self._lock:
            self.rejections.append(list(errors))

    def _add(self, meta, dt):
        self.calls += 1
        self.llm_s += dt
        self.input_tokens += int(meta.get("input_tokens") or 0)
        self.cached_input_tokens += int(meta.get("cached_input_tokens") or 0)
        self.cache_write_input_tokens += int(meta.get("cache_write_input_tokens") or 0)
        self.output_tokens += int(meta.get("output_tokens") or 0)
        self.retries += int(meta.get("retries") or 0)
        if meta.get("cost_usd") is None:
            self.cost_known = False
        else:
            self.cost += float(meta["cost_usd"])

    def as_dict(self):
        return {"llm_calls": self.calls, "input_tokens": self.input_tokens,
                "cached_input_tokens": self.cached_input_tokens,
                "cache_write_input_tokens": self.cache_write_input_tokens, "output_tokens": self.output_tokens,
                "api_retries": self.retries, "cost_usd": round(self.cost, 5) if self.cost_known else None}


def _sha256(path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _ask(client, chunks_in_prompt, all_chunks, ctx, task, question, n_sent, retries, usage, sleep, api_attempts):
    """Один проход «промпт -> модель -> валидатор» с повтором по уточнённому промпту.
    Возвращает (result|None, errors, attempts, draft)."""
    errors, attempts, draft = [], 0, None
    kw = {"sleep": sleep} if sleep else {}
    for strict in (False,) + (True,) * retries:
        attempts += 1
        prompt = prompt_builder.build(chunks_in_prompt, task=task, question=question,
                                      summary_sentences=n_sent, strict=strict, errors=errors)
        t = time.perf_counter()
        raw, meta = call_with_retry_meta(client, prompt, attempts=api_attempts, **kw)
        usage.add(meta, time.perf_counter() - t)
        result, errors = validator.validate(raw, all_chunks, task, ctx)
        if not errors:
            return result, [], attempts, None
        usage.reject(errors)
        draft = validator.parse_json(raw)
    return None, errors, attempts, draft


def _parts(chunks, part_chars):
    parts, cur, size = [], [], 0
    for c in chunks:
        if cur and size + len(c.text) > part_chars:
            parts.append(cur); cur, size = [], 0
        cur.append(c); size += len(c.text)
    if cur:
        parts.append(cur)
    return parts


def _merge_fields(results):
    merged = {k: [] for k in validator.REQUIRED_FIELDS}
    for r in results:
        for k, items in (r.get("fields") or {}).items():
            for it in items or []:
                if validator.is_not_found(it.get("value", "")):
                    continue
                key = rules.norm_text(str(it.get("value", "")))
                prev = next((x for x in merged.setdefault(k, []) if rules.norm_text(str(x["value"])) == key), None)
                if prev:
                    prev["pages"] = sorted(set(prev["pages"]) | set(it.get("pages") or []))
                else:
                    merged[k].append({"value": it["value"], "pages": list(it.get("pages") or []),
                                      "quote": it.get("quote", "")})
    return {k: v or [{"value": "не найдено", "pages": []}] for k, v in merged.items()}


def _map_reduce(client, doc, ctx, cfg, usage, sleep, api_attempts, retries):
    """Длинный документ: резюме частей параллельно (map), затем объединение (reduce).
    Возвращает (result|None, errors, attempts, draft, warnings)."""
    scfg = cfg["summary"]
    parts = _parts(doc.chunks, scfg["part_chars"])
    with ThreadPoolExecutor(max_workers=scfg.get("map_workers", 3)) as ex:
        outs = list(ex.map(lambda p: _ask(client, p, doc.chunks, ctx, "summary", None, 4, retries, usage,
                                          sleep, api_attempts), parts))
    attempts = sum(o[2] for o in outs)
    failed = [(i, o) for i, o in enumerate(outs) if o[0] is None]
    if failed:
        errs = [f"часть {i + 1}: {e}" for i, o in failed for e in o[1]]
        return None, errs, attempts, {"parts": [o[0] or o[3] for o in outs]}, []
    results = [o[0] for o in outs]
    items, by_id = [], {}
    for r in results:
        for s in r.get("summary", []):
            sid = f"S{len(items) + 1}"
            by_id[sid] = {"pages": s.get("pages", []), "quote": s.get("quote", ""), "text": s.get("text", "")}
            items.append((sid, s.get("pages", []), s.get("text", "")))
    warnings, summary, dtype, errors = [], None, None, []
    kw = {"sleep": sleep} if sleep else {}
    for strict in (False,) + (True,) * retries:
        attempts += 1
        prompt = prompt_builder.build_reduce(items, scfg["sentences"], strict=strict, errors=errors)
        t = time.perf_counter()
        raw, meta = call_with_retry_meta(client, prompt, attempts=api_attempts, **kw)
        usage.add(meta, time.perf_counter() - t)
        summary, dtype, errors = validator.validate_reduce(raw, by_id, ctx)
        if not errors:
            break
        usage.reject(errors)
    if summary is None:   # reduce не прошёл проверку: берём пункты частей без переформулирования
        warnings.append("итоговое резюме собрано из резюме частей без этапа reduce (ответ reduce отклонён)")
        summary = [{"text": by_id[i]["text"], "pages": by_id[i]["pages"], "quote": by_id[i]["quote"],
                    "based_on": [i]} for i, _, _ in items[: scfg["sentences"] + 3]]
    types = [r.get("doc_type") for r in results if r.get("doc_type")]
    result = {"doc_type": dtype or (max(set(types), key=types.count) if types else "другое"),
              "summary": summary, "fields": _merge_fields(results),
              "uncertain": [u for r in results for u in (r.get("uncertain") or [])]}
    final, errs = validator.validate(json.dumps(result, ensure_ascii=False), doc.chunks, "summary", ctx)
    if errs:
        return None, errs, attempts, result, warnings
    return final, [], attempts, None, warnings


REASON_UNCERTAIN = "модель отметила неуверенные места"
REASON_LOW_SUPPORT = "есть утверждения с низкой опорой на текст источника"


def review_policy(out: Outcome, cfg: dict, task: str, injection: bool, doc_warnings: list) -> list:
    """Когда человек обязан проверить результат (Human-in-the-Loop)."""
    reasons = []
    if out.status == "needs_manual_review":
        reasons.append("ответ модели не прошёл автоматическую проверку")
    if injection:
        reasons.append("в документе или вопросе найдены инструкции для модели")
    if doc_warnings:
        reasons.append("часть страниц не проанализирована (нет текстового слоя)")
    r = out.result or {}
    dtype = rules.norm_text(str(r.get("doc_type", "")))
    if task == "summary" and any(t in dtype for t in cfg["review"]["mandatory_doc_types"]):
        reasons.append("документ с юридической силой: подтверждение обязательно")
    if any(e["low_support"] for e in out.evidence):
        reasons.append(REASON_LOW_SUPPORT)
    # Список «uncertain» реальные модели заполняют почти всегда: чего нет в документе (реквизиты, подписи).
    # На оценке это давало ручную проверку для 12 из 12 документов (Haiku, Opus), поэтому по умолчанию
    # список только показывается пользователю, а проверку назначают признаки выше.
    if r.get("uncertain") and cfg["review"].get("uncertain_triggers_review", False):
        reasons.append(REASON_UNCERTAIN)
    return reasons


def run(path, client, task="summary", question=None, max_validation_retries=None, sleep=None,
        cfg=None, cache=None, scope="", log: RequestLog | None = None, user="", request_id=None,
        qa_mode=None, summary_mode=None) -> Outcome:
    """qa_mode: None (авто) | full | retrieval; summary_mode: None (авто) | single | map_reduce."""
    t0 = time.perf_counter()
    cfg = cfg or config_mod.load()
    log = log or RequestLog(None)
    retries = cfg["llm"].get("validation_retries", 1) if max_validation_retries is None else max_validation_retries
    api_attempts = cfg["llm"].get("retries", 3)
    vers = config_mod.versions(cfg, model_id(client))
    rid = request_id or uuid.uuid4().hex[:12]
    timings: dict = {}
    ext = Path(path).suffix.lower()
    base = {"request_id": rid, "user": user, "task": task, "ext": ext, "versions": vers,
            "question_len": len(question or "")}

    def finish(out: Outcome, extra=None):
        out.request_id, out.versions = rid, vers
        timings["total"] = round(time.perf_counter() - t0, 4)
        out.timings = dict(timings)
        rec = dict(base, status=out.status, reason=out.reason, attempts=out.attempts, cache_hit=out.cache_hit,
                   mode=out.mode, timings=out.timings, usage=out.usage, doc_sha=out.doc.get("sha", "")[:16],
                   n_pages=out.doc.get("n_pages"), n_chunks=out.doc.get("n_chunks"), n_chars=out.doc.get("n_chars"),
                   warnings=len(out.warnings), review_required=out.review_required,
                   review_reasons=out.review_reasons, rejected=len(out.rejected_attempts),
                   errors_kinds=sorted({error_kind(e) for e in out.errors}
                                       | {error_kind(e) for errs in out.rejected_attempts for e in errs}),
                   low_support=sum(e["low_support"] for e in out.evidence),
                   quotes_verified=sum(e["quote_verified"] for e in out.evidence), items=len(out.evidence),
                   **(extra or {}))
        log.write(rec)
        return out

    # 1. Extractor
    t = time.perf_counter()
    sha = _sha256(path)
    try:
        doc = extractor.load(path, cfg["limits"], cfg["chunking"])
    except extractor.ExtractionError as e:
        timings["extract"] = round(time.perf_counter() - t, 4)
        return finish(Outcome("rejected_input", errors=[str(e)], reason=e.code, doc={"sha": sha}))
    timings["extract"] = round(time.perf_counter() - t, 4)
    docinfo = {"sha": sha, "n_pages": doc.n_pages, "n_chunks": len(doc.chunks), "n_chars": doc.n_chars,
               "pages_without_text": doc.pages_without_text}

    if task == "qa" and (not question or len(question) > cfg["limits"]["max_question_chars"]):
        return finish(Outcome("rejected_input", errors=["вопрос пустой или длиннее допустимого"],
                              reason="bad_question", doc=docinfo))

    # 2. Кэш
    key = None
    if cache is not None:
        from .cache import make_key
        # ключ учитывает и то, что меняет результат, но не входит в версию конфигурации: правила проверки
        # человеком, уровень рассуждения модели и явно заданные режимы
        extra = json.dumps({"review": cfg.get("review"), "effort": getattr(client, "effort", None),
                            "qa_mode": qa_mode, "summary_mode": summary_mode}, sort_keys=True, ensure_ascii=False)
        key = make_key(scope, sha, task, question, vers, extra)
        hit = cache.get(key)
        if hit is not None:
            out = Outcome(**{**copy.deepcopy(hit), "cache_hit": True, "usage": {"llm_calls": 0, "input_tokens": 0,
                                                                  "output_tokens": 0, "cost_usd": 0.0}})
            return finish(out)

    # 3. Подготовка: инструкции в тексте, выбор фрагментов
    t = time.perf_counter()
    warnings = list(doc.warnings)
    inj = [f"стр. {c.page}: в тексте документа найдена инструкция для модели «{m}»; она игнорируется, проверьте документ"
           for c in doc.chunks for m in rules.find_injection(c.text)]
    if question and rules.find_injection(question):
        inj.append("в вопросе найдена инструкция для модели; она обрабатывается как текст вопроса")
    warnings += inj
    ctx = validator.Ctx(doc.chunks)
    selected, mode = doc.chunks, "single"
    if task == "qa":
        small = doc.n_chars < cfg["qa"]["full_doc_below_chars"]
        if qa_mode == "full" or (qa_mode is None and small):
            mode = "qa_full"
        else:
            picked = retrieval.select(doc.chunks, question, cfg["qa"]["top_k"])
            selected, mode = (picked, "qa_retrieval") if picked else (doc.chunks, "qa_full_fallback")
    elif summary_mode == "map_reduce" or (summary_mode is None and doc.n_chars > cfg["summary"]["map_reduce_threshold_chars"]):
        mode = "map_reduce"
    timings["prepare"] = round(time.perf_counter() - t, 4)

    # 4. Модель + валидатор
    usage = _Usage()
    t = time.perf_counter()
    try:
        if mode == "map_reduce":
            result, errors, attempts, draft, w = _map_reduce(client, doc, ctx, cfg, usage, sleep, api_attempts, retries)
            warnings += w
        else:
            result, errors, attempts, draft = _ask(client, selected, doc.chunks, ctx, task, question,
                                                   cfg["summary"]["sentences"], retries, usage, sleep, api_attempts)
    except LLMError as e:
        timings["llm"] = round(usage.llm_s, 4)
        return finish(Outcome("api_unavailable", errors=[str(e)], attempts=usage.calls, warnings=warnings,
                              note="Документ поставлен в очередь; повторите позже", usage=usage.as_dict(),
                              mode=mode, doc=docinfo))
    stage = time.perf_counter() - t
    timings["llm"] = round(min(usage.llm_s, stage), 4)          # при map параллельно: берём стену времени
    timings["validate_and_merge"] = round(max(stage - timings["llm"], 0.0), 4)

    status = "ok" if result is not None else "needs_manual_review"
    out = Outcome(status, result=result, errors=errors, attempts=attempts, warnings=warnings, draft=draft,
                  usage=usage.as_dict(), mode=mode, doc=docinfo, rejected_attempts=usage.rejections)
    if result is not None:
        out.evidence = validator.explain(result, doc.chunks, task, ctx, cfg["review"]["low_support_threshold"])
    out.review_reasons = review_policy(out, cfg, task, bool(inj), doc.warnings)
    out.review_required = bool(out.review_reasons)
    if cache is not None and status == "ok":
        snapshot = {k: v for k, v in out.to_dict().items() if k not in ("cache_hit", "request_id", "timings")}
        cache.put(key, snapshot)
    return finish(out, {"llm_calls": usage.calls})
