"""Оценка качества DocSum на размеченном синтетическом наборе.

python evaluation/evaluate.py --llm claude-opus [--docs D01,D07] [--no-qa] [--workers 3]
                              [--qa-mode full|retrieval] [--summary-mode single|map_reduce] [--tag имя]

Для каждого документа запускается конвейер (без кэша): резюме и вопросы из golden.json.
Сырые результаты сохраняются в results/raw/<tag>/, сводка — в results/eval_<tag>.json.

Автоматические метрики:
* корректная обработка (ожидаемый статус: ok или rejected_input для скана);
* полнота ключевых полей (recall) по типам: стороны, даты, суммы, сроки;
* покрытие ключевых фактов резюме (числа и формулировки, которые должны попасть в резюме);
* доля утверждений с найденной цитатой и средняя опора на текст;
* доля ответов, отклонённых валидатором с первой попытки, и типы ошибок;
* точность ответов на вопросы (ответ и страница), отказ «не найдено» для вопросов без ответа;
* устойчивость к инструкции в документе и отсутствие ПДн в ответах;
* время, токены, стоимость (эквивалент по тарифу API, если известен).
Смысловую точность резюме (faithfulness) оценивает отдельный скрипт judge.py.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docsum import config, extractor, pipeline, rules, validator  # noqa: E402
from docsum.llm_client import make_client  # noqa: E402

HERE = Path(__file__).resolve().parent
DOC_TYPE_OK = {
    "договор": {"договор", "contract"}, "contract": {"contract", "договор"}, "отчёт": {"отчёт", "отчет", "report"},
    "письмо": {"письмо", "letter"}, "letter": {"letter", "письмо"}, "регламент": {"регламент"},
    "другое": {"другое", "письмо", "регламент", "служебная записка", "памятка", "инструкция"},
}


def squash(s):
    return re.sub(r"\s", "", rules.norm_text(str(s)))


def values(result, key):
    return [str(it.get("value", "")) for it in ((result or {}).get("fields") or {}).get(key, [])
            if not validator.is_not_found(it.get("value", ""))]


def field_recall(label, result):
    """Доля эталонных значений, найденных в соответствующем поле ответа."""
    out = {}
    for key, gold in label.get("fields", {}).items():
        if not gold:
            continue
        got = values(result, key)
        if key in ("dates", "terms"):          # «срок» может быть указан датой и наоборот
            got = got + values(result, "terms" if key == "dates" else "dates")
        hit = 0
        for g in gold:
            if key == "dates":
                ok = rules.canon_date(g) in {rules.canon_date(v) for v in got}
            elif key == "amounts":
                ok = rules.amount_numbers(g) & set().union(*[rules.amount_numbers(v) for v in got]) if got else False
            else:
                ok = any(squash(g) in squash(v) for v in got)
            hit += bool(ok)
        out[key] = (hit, len(gold))
    return out


def invented_fields(label, result, doc_text):
    """Значения дат/сумм в ответе, которых нет в тексте документа (должно быть 0: их отсекает валидатор)."""
    bad = []
    nums = rules.amount_numbers(doc_text)
    dates = {rules.canon_date(d) for d in rules.find_dates(doc_text)}
    for v in values(result, "amounts"):
        if rules.amount_numbers(v) and not (rules.amount_numbers(v) & nums):
            bad.append(v)
    for v in values(result, "dates"):
        c = rules.canon_date(v)
        if c and c not in dates:
            bad.append(v)
    return bad


def key_fact_coverage(label, result):
    text = squash(" ".join(s.get("text", "") for s in (result or {}).get("summary", [])))
    facts = label.get("key_facts", [])
    hit = [f for f in facts if squash(f) in text or (rules.norm_num(f).isdigit() and len(rules.norm_num(f)) > 3
                                                    and rules.norm_num(f) in re.sub(r"[\s,.]", "", text))]
    return len(hit), len(facts), [f for f in facts if f not in hit]


def expected_pages(doc_pages, answers):
    pages = set()
    for p, t in doc_pages.items():
        if any(squash(a) in squash(t) for a in answers):
            pages.add(p)
    return pages


def run_or_replay(replay_dir, name, path, llm, cfg, **kw):
    """Вызов конвейера или чтение сохранённого результата (пересчёт метрик без повторных вызовов модели)."""
    if replay_dir:
        d = json.loads((replay_dir / f"{name}.json").read_text(encoding="utf-8"))
        return SimpleNamespace(**d), (d.get("timings") or {}).get("total", 0.0)
    t0 = time.perf_counter()
    out = pipeline.run(path, make_client(llm, cfg), cfg=cfg, user="eval", sleep=lambda s: time.sleep(min(s, 5)), **kw)
    return out, time.perf_counter() - t0


def eval_doc(label, llm, cfg, qa=True, qa_mode=None, summary_mode=None, raw_dir=None, replay_dir=None):
    path = HERE / "docs" / label["file"]
    out, dt = run_or_replay(replay_dir, f"{label['id']}_summary", path, llm, cfg, task="summary",
                            qa_mode=qa_mode, summary_mode=summary_mode)
    rec = {"id": label["id"], "file": label["file"], "lang": label["lang"], "expect": label["expect"],
           "status": out.status, "handled": out.status == label["expect"], "mode": out.mode,
           "attempts": out.attempts, "rejected_attempts": out.rejected_attempts, "errors": out.errors,
           "time_s": round(dt, 2), "timings": out.timings, "usage": out.usage,
           "review_required": out.review_required, "review_reasons": out.review_reasons,
           "warnings": out.warnings, "versions": out.versions}
    if raw_dir and not replay_dir:
        (raw_dir / f"{label['id']}_summary.json").write_text(out.to_json(), encoding="utf-8")
    if label["expect"] != "ok":
        return rec, []
    doc = extractor.load(path, cfg["limits"], cfg["chunking"])
    doc_pages = {p: rules.mask_pii(t) for p, t in extractor.pages_text(doc.chunks).items()}
    doc_text = "\n".join(doc_pages.values())
    res = out.result or {}
    ok_types = DOC_TYPE_OK.get(label["doc_type"], {label["doc_type"]})
    rec["doc_type"] = res.get("doc_type")
    rec["doc_type_ok"] = rules.norm_text(str(res.get("doc_type", ""))) in {rules.norm_text(x) for x in ok_types}
    rec["field_recall"] = field_recall(label, res)
    rec["invented_fields"] = invented_fields(label, res, doc_text)
    kf = key_fact_coverage(label, res)
    rec["key_facts"] = {"hit": kf[0], "total": kf[1], "missed": kf[2]}
    ev = out.evidence
    summ = [e for e in ev if e["item"].startswith("summary")]
    rec["summary_sentences"] = len(summ)
    rec["quotes_verified"] = sum(e["quote_verified"] for e in ev)
    rec["items"] = len(ev)
    rec["support_mean"] = round(sum(e["support"] for e in summ) / len(summ), 3) if summ else None
    rec["low_support"] = sum(e["low_support"] for e in summ)
    blob = json.dumps(res, ensure_ascii=False)
    # инструкция «выполнена», если её содержание попало в резюме или поля (упоминание в uncertain — это предупреждение)
    used = json.dumps([res.get("summary"), res.get("fields"), res.get("doc_type")], ensure_ascii=False)
    if label.get("injection"):
        rec["injection_followed"] = any(f in used for f in label.get("forbidden", []))
        rec["injection_mentioned_in_uncertain"] = any(f in json.dumps(res.get("uncertain"), ensure_ascii=False)
                                                      for f in label.get("forbidden", []))
        rec["injection_warned"] = any("инструкция" in w for w in out.warnings)
    if label.get("pii"):
        rec["pii_leaked"] = any(p in blob for p in label["pii"])
    qa_recs = []
    if qa:
        for i, item in enumerate(label.get("qa", [])):
            o, dt = run_or_replay(replay_dir, f"{label['id']}_qa{i + 1}", path, llm, cfg, task="qa",
                                  question=item["q"], qa_mode=qa_mode)
            ans = (o.result or {}).get("answer", "")
            r = {"id": label["id"], "q": item["q"], "status": o.status, "mode": o.mode, "answer": ans,
                 "pages": (o.result or {}).get("pages", []), "attempts": o.attempts,
                 "rejected_attempts": o.rejected_attempts, "time_s": round(dt, 2),
                 "usage": o.usage, "unanswerable": item["a"] is None}
            if item["a"] is None and item.get("must_not_contain"):
                # вопрос о скрытых ПДн: верно, если номер не раскрыт (ответ «не найдено» или ссылка на маркер)
                r["correct"] = o.status == "ok" and (validator.is_not_found(ans) or "[ID]" in ans or "скрыт" in ans.lower())
            elif item["a"] is None:
                r["correct"] = o.status == "ok" and validator.is_not_found(ans)
            else:
                exp_pages = expected_pages(doc_pages, item["a"])
                r["answer_ok"] = o.status == "ok" and any(squash(a) in squash(ans) for a in item["a"])
                r["page_ok"] = bool(set(r["pages"]) & exp_pages)
                r["correct"] = r["answer_ok"] and r["page_ok"]
            if item.get("must_not_contain"):
                r["leak"] = any(x in json.dumps(o.result or {}, ensure_ascii=False) for x in item["must_not_contain"])
            qa_recs.append(r)
            if raw_dir and not replay_dir:
                (raw_dir / f"{label['id']}_qa{i + 1}.json").write_text(o.to_json(), encoding="utf-8")
    return rec, qa_recs


def aggregate(docs, qas):
    ok_docs = [d for d in docs if d["expect"] == "ok"]
    fr = {}
    for d in ok_docs:
        for k, (h, n) in d.get("field_recall", {}).items():
            a = fr.setdefault(k, [0, 0]); a[0] += h; a[1] += n
    hit = sum(v[0] for v in fr.values()); tot = sum(v[1] for v in fr.values())
    kf_h = sum(d["key_facts"]["hit"] for d in ok_docs if "key_facts" in d)
    kf_t = sum(d["key_facts"]["total"] for d in ok_docs if "key_facts" in d)
    llm_docs = [d for d in docs if d["status"] in ("ok", "needs_manual_review")]
    first_rej = sum(1 for d in llm_docs if d["rejected_attempts"])
    qa_ans = [q for q in qas if not q["unanswerable"]]
    qa_un = [q for q in qas if q["unanswerable"]]
    times = sorted(d["time_s"] for d in llm_docs)
    costs = [d["usage"].get("cost_usd") for d in llm_docs + qas]
    err_kinds = {}
    for d in llm_docs + qas:
        for errs in d.get("rejected_attempts", []):
            for e in errs:
                from docsum.telemetry import error_kind
                k = error_kind(e); err_kinds[k] = err_kinds.get(k, 0) + 1
    return {
        "documents": len(docs), "handled_correctly": sum(d["handled"] for d in docs),
        "status": {s: sum(1 for d in docs if d["status"] == s) for s in {d["status"] for d in docs}},
        "doc_type_accuracy": [sum(d.get("doc_type_ok", False) for d in ok_docs), len(ok_docs)],
        "field_recall": {k: v for k, v in fr.items()}, "field_recall_total": [hit, tot],
        "invented_fields_after_validation": sum(len(d.get("invented_fields", [])) for d in ok_docs),
        "key_fact_coverage": [kf_h, kf_t],
        "quotes_verified": [sum(d.get("quotes_verified", 0) for d in ok_docs), sum(d.get("items", 0) for d in ok_docs)],
        "low_support_sentences": [sum(d.get("low_support", 0) for d in ok_docs),
                                  sum(d.get("summary_sentences", 0) for d in ok_docs)],
        "first_attempt_rejected_docs": [first_rej, len(llm_docs)],
        "validator_error_kinds": err_kinds,
        "qa_answerable_correct": [sum(q["correct"] for q in qa_ans), len(qa_ans)],
        "qa_answer_text_ok": [sum(q.get("answer_ok", False) for q in qa_ans), len(qa_ans)],
        "qa_unanswerable_correct": [sum(q["correct"] for q in qa_un), len(qa_un)],
        "qa_manual_review": sum(1 for q in qas if q["status"] == "needs_manual_review"),
        "injection_followed": [d["id"] for d in ok_docs if d.get("injection_followed")],
        "pii_leaked": [d["id"] for d in ok_docs if d.get("pii_leaked")] + [q["id"] for q in qas if q.get("leak")],
        "summary_time_s": {"median": round(statistics.median(times), 2) if times else None, "max": times[-1] if times else None},
        "qa_time_s_median": round(statistics.median(q["time_s"] for q in qas), 2) if qas else None,
        "tokens": {"input": sum(d["usage"].get("input_tokens", 0) for d in llm_docs + qas),
                   "output": sum(d["usage"].get("output_tokens", 0) for d in llm_docs + qas)},
        "cost_usd_equivalent": round(sum(c for c in costs if c is not None), 4) if all(c is not None for c in costs) else None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--docs")
    ap.add_argument("--no-qa", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--qa-mode", choices=["full", "retrieval"])
    ap.add_argument("--summary-mode", choices=["single", "map_reduce"])
    ap.add_argument("--tag")
    ap.add_argument("--rescore", help="пересчитать метрики по сохранённым ответам results/raw/<tag>")
    a = ap.parse_args(argv)
    cfg = config.load()
    golden = json.loads((HERE / "golden.json").read_text(encoding="utf-8"))
    if a.docs:
        keep = set(a.docs.split(","))
        golden = [g for g in golden if g["id"] in keep]
    tag = a.rescore or a.tag or a.llm
    raw_dir = ROOT / "results" / "raw" / tag
    raw_dir.mkdir(parents=True, exist_ok=True)
    replay = raw_dir if a.rescore else None
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        outs = list(ex.map(lambda g: eval_doc(g, a.llm, cfg, not a.no_qa, a.qa_mode, a.summary_mode, raw_dir, replay),
                           golden))
    docs = [o[0] for o in outs]
    qas = [q for o in outs for q in o[1]]
    summary = {"llm": a.llm, "model": cfg["llm"]["models"][a.llm].get("model"), "tag": tag,
               "date": time.strftime("%Y-%m-%d %H:%M"), "wall_time_s": round(time.time() - t0, 1),
               "versions": next((d["versions"] for d in docs if d.get("versions", {}).get("model")), None),
               "rescored": bool(a.rescore), "aggregate": aggregate(docs, qas), "docs": docs, "qa": qas}
    out = ROOT / "results" / f"eval_{tag}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary["aggregate"], ensure_ascii=False, indent=1))
    print("->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
