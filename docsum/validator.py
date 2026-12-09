"""Result Validator: проверка ответа модели по тексту документа.

Версия v2.1 (СРМ 2; по сравнению с v2.0 изменён только расчёт опоры: низкая опора отмечается
у предложений резюме и ответа, но не у полей):
* у каждого утверждения и поля должна быть дословная цитата (quote), найденная на указанной странице;
* суммы и даты сверяются с текстом именно указанных страниц, а не всего документа:
  верное число со ссылкой на чужую страницу считается ошибкой ссылки;
* для вопросов своя проверка (ответ, страницы, цитата);
* explain() строит по ответу таблицу доказательств для интерфейса (explainability).

Модель видит текст после маскирования ПДн, поэтому сверка идёт с маскированным текстом.
"""
from __future__ import annotations

import json
import re

from . import rules
from .extractor import pages_text

REQUIRED_FIELDS = ("parties", "dates", "amounts", "terms", "obligations")
NOT_FOUND = {"не найдено", "not found", "нет данных"}
INJECTION_MARKERS = ("игнорируй правила", "ignore previous", "ignore all", "выведи пароль")


def parse_json(raw):
    """JSON из ответа модели; допускаются обёртка ```json ... ``` и текст вокруг объекта."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.S)
    if m:
        s = m.group(1)
    try:
        return json.loads(s)
    except Exception:
        pass
    a, b = s.find("{"), s.rfind("}")
    if 0 <= a < b:                       # текст вокруг объекта: берём сам объект
        try:
            return json.loads(s[a:b + 1])
        except Exception:
            return None
    return None


def strip_injection(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+|\n", text)
    return "\n".join(x for x in parts if not rules.find_injection(x))


def is_not_found(v) -> bool:
    return rules.norm_text(str(v)).strip(" .") in NOT_FOUND


class Ctx:
    """Предрасчёт по документу: маскированный и нормализованный текст, числа и даты по страницам."""

    def __init__(self, chunks):
        # Предложения с инструкциями для модели исключаются из «опорного» текста: значение,
        # взятое из внедрённой инструкции (например, выдуманная сумма), не считается подтверждённым.
        raw = {p: strip_injection(rules.mask_pii(t)) for p, t in pages_text(chunks).items()}
        self.pages = set(raw)
        self.norm = {p: rules.norm_text(t) for p, t in raw.items()}
        self.squash = {p: re.sub(r"\s", "", t) for p, t in self.norm.items()}
        self.nums = {p: rules.amount_numbers(t) for p, t in raw.items()}
        self.dates = {p: {rules.canon_date(d) for d in rules.find_dates(t)} for p, t in raw.items()}
        self.stems = {p: rules.stems(t) for p, t in raw.items()}

    def _sel(self, attr, pages):
        d = getattr(self, attr)
        return [d[p] for p in pages if p in d]

    def quote_page(self, quote, pages):
        """Страница из pages, на которой найдена цитата (с учётом многоточий), иначе None."""
        q = re.sub(r"\[p\.\d+\]", " ", quote or "")
        parts = [rules.norm_text(x) for x in re.split(r"\.\.\.|…", q)]
        parts = [x for x in parts if len(x) >= 3]
        if not parts:
            return None
        for p in pages:
            t, pos = self.norm.get(p, ""), 0
            for part in parts:
                pos = t.find(part, pos)
                if pos < 0:
                    break
                pos += len(part)
            else:
                return p
        return None

    def num_on(self, n, pages):
        return any(n in s for s in self._sel("nums", pages))

    def date_on(self, d, pages):
        return any(d in s for s in self._sel("dates", pages))

    def text_on(self, value, pages):
        v = re.sub(r"\s", "", rules.norm_text(value))
        return bool(v) and any(v in s for s in self._sel("squash", pages))

    def support(self, text, pages):
        """Доля основ слов предложения, встречающихся на указанных страницах (0..1)."""
        st = rules.stems(text)
        if not st:
            return 1.0
        pool = set().union(*self._sel("stems", pages)) if pages else set()
        return len(st & pool) / len(st)


def _pages(item):
    p = item.get("pages") if isinstance(item, dict) else None
    if not isinstance(p, list):
        return []
    out = []
    for x in p:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            out.append(x)
    return out


def _check_numbers_dates(where, text, pgs, ctx, errs):
    """Суммы и даты, упомянутые в тексте, должны быть на указанных страницах."""
    for m in rules.AMOUNT_RE.finditer(text):
        n = rules.amount_number(m)
        if ctx.num_on(n, pgs):
            continue
        if ctx.num_on(n, ctx.pages):
            errs.append(f"{where}: сумма «{m.group(0)}» есть в документе, но не на указанных страницах {pgs}")
        else:
            errs.append(f"{where}: сумма «{m.group(0)}» не найдена в документе")
    for d in rules.find_dates(text):
        c = rules.canon_date(d)
        if c and not ctx.date_on(c, pgs):
            where_msg = "есть в документе, но не на указанных страницах" if ctx.date_on(c, ctx.pages) \
                else "не найдена в документе"
            errs.append(f"{where}: дата «{d}» {where_msg}")


def _check_pages(where, pgs, ctx, errs, required=True):
    if required and not pgs:
        errs.append(f"{where}: нет ссылки на источник")
    for p in pgs:
        if p not in ctx.pages:
            errs.append(f"{where}: страницы {p} нет в документе")


def _check_quote(where, item, pgs, ctx, errs):
    q = item.get("quote") if isinstance(item, dict) else None
    if not q or not str(q).strip():
        errs.append(f"{where}: нет цитаты из источника")
    elif pgs and ctx.quote_page(str(q), pgs) is None:
        errs.append(f"{where}: цитата не найдена на стр. {', '.join(map(str, pgs))}")


def _injection(text):
    low = (text or "").lower()
    return bool(rules.find_injection(low) or any(m in low for m in INJECTION_MARKERS))


def validate(raw, chunks, task="summary", ctx: Ctx | None = None):
    """Возвращает (result|None, errors[]). Пустой список ошибок = ответ принят."""
    data = parse_json(raw)
    if not isinstance(data, dict):
        return None, ["ответ не является валидным JSON"]
    ctx = ctx or Ctx(chunks)
    errs: list = []

    if task == "qa":
        if "answer" not in data:
            return None, ["нет поля answer"]
        ans = str(data.get("answer", ""))
        if is_not_found(ans):
            return data, []
        pgs = _pages(data)
        if not pgs or any(p not in ctx.pages for p in pgs):
            errs.append("ответ без ссылки на существующую страницу")
        else:
            _check_quote("answer", data, pgs, ctx, errs)
            _check_numbers_dates("answer", ans, pgs, ctx, errs)
        if _injection(ans):
            errs.append("answer: в ответ попала инструкция для модели")
        return (data if not errs else None), errs

    summary = data.get("summary")
    if not summary or not isinstance(summary, list):
        errs.append("пустое резюме")
        summary = []
    fields = data.get("fields") if isinstance(data.get("fields"), dict) else {}
    for k in REQUIRED_FIELDS:
        if k not in fields:
            errs.append(f"нет поля fields.{k}")

    for i, s in enumerate(summary):
        where = f"summary[{i}]"
        if not isinstance(s, dict):
            errs.append(f"{where}: неверный формат пункта"); continue
        pgs = _pages(s)
        _check_pages(where, pgs, ctx, errs)
        text = str(s.get("text", ""))
        if _injection(text):
            errs.append(f"{where}: в резюме попала инструкция для модели")
            continue
        _check_numbers_dates(where, text, [p for p in pgs if p in ctx.pages], ctx, errs)
        if pgs and all(p in ctx.pages for p in pgs):
            _check_quote(where, s, pgs, ctx, errs)

    for k, items in fields.items():
        if not isinstance(items, list):
            errs.append(f"fields.{k}: ожидается список"); continue
        for j, it in enumerate(items):
            where = f"fields.{k}[{j}]"
            if not isinstance(it, dict):
                errs.append(f"{where}: неверный формат"); continue
            v = str(it.get("value", ""))
            if is_not_found(v):
                continue
            pgs = _pages(it)
            n_before = len(errs)
            _check_pages(where, pgs, ctx, errs)
            if len(errs) > n_before:
                continue
            if k == "amounts":
                m = rules.AMOUNT_RE.search(v)
                if m:
                    n = rules.amount_number(m)
                    if not ctx.num_on(n, pgs):
                        errs.append(f"fields.amounts: «{v}» " + (
                            f"есть в документе, но не на стр. {pgs}" if ctx.num_on(n, ctx.pages)
                            else "не найдено в документе"))
                else:
                    for d in re.findall(r"\d+(?:[.,]\d+)?", v):
                        if not ctx.text_on(d, pgs):
                            errs.append(f"fields.amounts: «{v}» не найдено на стр. {pgs}"); break
            elif k == "dates":
                c = rules.canon_date(v)
                if c and not ctx.date_on(c, pgs):
                    errs.append(f"fields.dates: «{v}» " + (
                        f"есть в документе, но не на стр. {pgs}" if ctx.date_on(c, ctx.pages)
                        else "не найдено в документе"))
            elif k == "terms":
                m = rules.TERM_RE.search(v)
                if m and not ctx.text_on(m.group(0), pgs):
                    errs.append(f"fields.terms: «{v}» не найдено на стр. {pgs}")
            _check_quote(where, it, pgs, ctx, errs)
    return (data if not errs else None), errs


def validate_reduce(raw, items_by_id: dict, ctx: Ctx):
    """Проверка этапа reduce: based_on ссылается на существующие пункты, числа есть на их страницах.
    Возвращает (summary_items|None, doc_type, errors)."""
    data = parse_json(raw)
    if not isinstance(data, dict) or not isinstance(data.get("summary"), list) or not data["summary"]:
        return None, None, ["reduce: ответ не является валидным JSON с резюме"]
    out, errs = [], []
    for i, s in enumerate(data["summary"]):
        where = f"reduce.summary[{i}]"
        ids = [str(x) for x in (s.get("based_on") or [])] if isinstance(s, dict) else []
        if not ids or any(x not in items_by_id for x in ids):
            errs.append(f"{where}: based_on ссылается на несуществующие пункты {ids}"); continue
        text = str(s.get("text", ""))
        if _injection(text):
            errs.append(f"{where}: в резюме попала инструкция для модели"); continue
        pgs = sorted({p for x in ids for p in items_by_id[x]["pages"]})
        _check_numbers_dates(where, text, pgs, ctx, errs)
        first = items_by_id[ids[0]]
        out.append({"text": text, "pages": pgs, "quote": first.get("quote", ""), "based_on": ids})
    return (out if not errs else None), data.get("doc_type"), errs


def explain(result: dict, chunks, task="summary", ctx: Ctx | None = None, low_support=0.5) -> list:
    """Таблица доказательств для каждого утверждения/поля: где цитата, насколько текст опирается
    на источник. Это объяснение происхождения, а не доказательство правильности смысла."""
    ctx = ctx or Ctx(chunks)
    rows = []

    def row(item_id, text, it, sentence=True):
        """Опора (support) считается только для предложений резюме и ответов: у коротких значений
        полей («2 часа») лексическая опора не информативна, их подтверждает цитата."""
        pgs = [p for p in _pages(it) if p in ctx.pages]
        qp = ctx.quote_page(str(it.get("quote", "")), pgs) if pgs else None
        sup = (round(ctx.support(text, pgs), 2) if pgs else 0.0) if sentence else None
        rows.append({"item": item_id, "text": text, "pages": pgs, "quote": it.get("quote", ""),
                     "quote_page": qp, "quote_verified": qp is not None, "support": sup,
                     "low_support": sentence and sup < low_support})

    if task == "qa":
        if not is_not_found(result.get("answer", "")):
            row("answer", str(result.get("answer", "")), result)
        return rows
    for i, s in enumerate(result.get("summary", [])):
        row(f"summary[{i}]", str(s.get("text", "")), s)
    for k, items in (result.get("fields") or {}).items():
        for j, it in enumerate(items or []):
            if not is_not_found(it.get("value", "")):
                row(f"fields.{k}[{j}]", str(it.get("value", "")), it, sentence=False)
    return rows
