"""Мониторинг по журналу запросов: показатели, сравнение с порогами, оповещения.

Развитие monitoring.py из практической работы 9: там показатели задавались таблицей задания,
здесь они считаются по фактическому журналу logs/requests.jsonl.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def read_log(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def pct(values, q):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 3)


def _rejected_first(r: dict) -> bool:
    """Ответ отклонён валидатором хотя бы один раз. В map-reduce attempts — число вызовов по всем частям,
    поэтому смотрим счётчик отклонений; для старых записей без него map-reduce не считаем отклонением."""
    if r["status"] == "needs_manual_review":
        return True
    if "rejected" in r:
        return r["rejected"] > 0
    return (r.get("attempts") or 1) > 1 and r.get("mode") != "map_reduce"


def summarize(records: list, thresholds: dict) -> dict:
    req = [r for r in records if r.get("status")]
    n = len(req)
    st = Counter(r["status"] for r in req)
    llm = [r for r in req if not r.get("cache_hit") and r["status"] in ("ok", "needs_manual_review")]
    lat = [r["timings"]["total"] for r in req if r.get("timings", {}).get("total") is not None and not r.get("cache_hit")]
    first_reject = [r for r in llm if _rejected_first(r)]
    tokens = sum((r.get("usage") or {}).get("input_tokens", 0) + (r.get("usage") or {}).get("output_tokens", 0)
                 for r in req)
    costs = [(r.get("usage") or {}).get("cost_usd") for r in req]
    m = {
        "requests": n,
        "status": dict(st),
        "error_rate": round((st["api_unavailable"]) / n, 3) if n else None,
        "rejected_input_rate": round(st["rejected_input"] / n, 3) if n else None,
        "manual_review_rate": round(sum(1 for r in req if r.get("review_required")) / n, 3) if n else None,
        "needs_manual_review_rate": round(st["needs_manual_review"] / n, 3) if n else None,
        "first_attempt_reject_rate": round(len(first_reject) / len(llm), 3) if llm else None,
        "injection_warning_rate": round(sum(1 for r in req if "в документе или вопросе найдены инструкции для модели"
                                            in (r.get("review_reasons") or [])) / n, 3) if n else None,
        "cache_hit_rate": round(sum(1 for r in req if r.get("cache_hit")) / n, 3) if n else None,
        "latency_p50_s": pct(lat, 0.5), "latency_p95_s": pct(lat, 0.95), "latency_max_s": max(lat) if lat else None,
        "tokens_total": tokens,
        "cost_usd_known": round(sum(c for c in costs if c is not None), 4),
        "error_kinds": dict(Counter(k for r in req for k in (r.get("errors_kinds") or []))),
        "models": dict(Counter((r.get("versions") or {}).get("model") for r in req)),
        "prompt_versions": dict(Counter((r.get("versions") or {}).get("prompt") for r in req)),
        "low_support_items": sum(r.get("low_support") or 0 for r in req),
        "review_decisions": dict(Counter(r.get("decision") for r in records if r.get("event") == "review")),
    }
    alerts = []
    checks = [("p95_latency_s", m["latency_p95_s"], ">"), ("error_rate", m["error_rate"], ">"),
              ("manual_review_rate", m["manual_review_rate"], ">"),
              ("injection_warning_rate", m["injection_warning_rate"], ">"),
              ("first_attempt_reject_rate", m["first_attempt_reject_rate"], ">")]
    for name, value, op in checks:
        thr = thresholds.get(name)
        if thr is not None and value is not None and value > thr:
            alerts.append({"metric": name, "value": value, "threshold": thr})
    m["alerts"] = alerts
    return m


def psi(ref: list, cur: list, edges: list) -> float:
    """Population Stability Index по корзинам edges: < 0.1 — стабильно, 0.1–0.25 — заметный сдвиг,
    > 0.25 — дрейф (сигнал проверить качество на новых документах)."""
    import math

    def shares(vals):
        cnt = [0] * (len(edges) + 1)
        for v in vals:
            cnt[sum(v > e for e in edges)] += 1
        n = max(len(vals), 1)
        return [max(c / n, 1e-4) for c in cnt]
    r, c = shares(ref), shares(cur)
    return round(sum((ci - ri) * math.log(ci / ri) for ri, ci in zip(r, c)), 4)


def drift(ref_records: list, cur_records: list) -> dict:
    """Дрейф входного потока относительно эталонного набора: длина документа и доля форматов."""
    from collections import Counter
    pages = lambda rs: [r.get("n_pages") or 0 for r in rs if r.get("n_pages") is not None]   # noqa: E731
    ext = lambda rs: Counter(r.get("ext") for r in rs)                                          # noqa: E731
    er, ec = ext(ref_records), ext(cur_records)
    nr, nc = max(sum(er.values()), 1), max(sum(ec.values()), 1)
    return {"psi_pages": psi(pages(ref_records), pages(cur_records), [1, 3, 10, 20]),
            "ext_share_ref": {k: round(v / nr, 2) for k, v in er.items()},
            "ext_share_cur": {k: round(v / nc, 2) for k, v in ec.items()},
            "rejected_share_cur": round(sum(1 for r in cur_records if r.get("status") == "rejected_input") / nc, 3)}
