"""Отчёт мониторинга по фактическим запросам.

python scripts/monitoring_report.py [--raw claude-haiku,claude-opus,gpt] [--log data/logs/requests.jsonl]

Источники: журнал API (logs/requests.jsonl) и сохранённые результаты прогонов оценки
(results/raw/<tag>), которые приводятся к формату записи журнала. Пороги — config/docsum.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docsum import config, monitoring, pipeline  # noqa: E402
from docsum.telemetry import error_kind  # noqa: E402


def current_policy(o, cfg):
    """Причины проверки по текущей политике. Сохранённые прогоны получены при прежней: список uncertain
    сам по себе отправлял результат на проверку (см. review.uncertain_triggers_review), а валидатор v2.0
    считал опору и для коротких значений полей (в v2.1 — только для предложений резюме и ответа)."""
    reasons = list(o.get("review_reasons") or [])
    if not cfg["review"].get("uncertain_triggers_review", False):
        reasons = [r for r in reasons if r != pipeline.REASON_UNCERTAIN]
    sentences = [e for e in o.get("evidence") or [] if str(e.get("item", "")).startswith(("summary[", "answer"))]
    if pipeline.REASON_LOW_SUPPORT in reasons and not any(e.get("low_support") for e in sentences):
        reasons.remove(pipeline.REASON_LOW_SUPPORT)
    return reasons


GOLDEN_EXT = {g["id"]: Path(g["file"]).suffix.lower()
              for g in json.loads((ROOT / "evaluation" / "golden.json").read_text(encoding="utf-8"))}


def from_raw(tag, cfg):
    recs = []
    for f in sorted((ROOT / "results" / "raw" / tag).glob("D*.json")):
        o = json.loads(f.read_text(encoding="utf-8"))
        reasons = current_policy(o, cfg)
        sent = [e for e in o.get("evidence", []) if e["item"].startswith("summary") or e["item"] == "answer"]
        recs.append({"status": o["status"], "timings": o["timings"], "usage": o["usage"], "attempts": o["attempts"],
                     "rejected": len(o.get("rejected_attempts", [])),
                     "cache_hit": o.get("cache_hit", False), "review_required": bool(reasons),
                     "review_reasons": reasons, "review_reasons_at_run": o["review_reasons"], "versions": o["versions"], "mode": o["mode"],
                     "n_pages": (o.get("doc") or {}).get("n_pages"), "ext": GOLDEN_EXT.get(f.name.split("_")[0]),
                     "task": "qa" if "_qa" in f.name else "summary",
                     "errors_kinds": sorted({error_kind(e) for a in o.get("rejected_attempts", []) for e in a}),
                     "low_support": sum(e["low_support"] for e in sent)})
    return recs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="claude-haiku,claude-opus,gpt")
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    cfg = config.load()
    thr = cfg["monitoring"]["thresholds"]
    report = {"thresholds": thr, "by_source": {}}
    for tag in [t for t in a.raw.split(",") if t]:
        if (ROOT / "results" / "raw" / tag).exists():
            recs = from_raw(tag, cfg)
            report["by_source"][tag] = monitoring.summarize(recs, thr)
    if a.log and Path(a.log).exists():
        log_all = monitoring.read_log(a.log)                  # запросы и события проверки человеком
        cur = [r for r in log_all if r.get("task")]
        report["by_source"]["api_log"] = monitoring.summarize(log_all, thr)
        # дрейф входного потока: эталонный набор (резюме) против документов из журнала API
        ref = [r for r in from_raw("claude-haiku", cfg) if r["task"] == "summary"]
        report["drift_vs_golden"] = monitoring.drift(ref, [r for r in cur if r["task"] == "summary"])
    out = ROOT / "results" / "monitoring_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if "drift_vs_golden" in report:
        print("drift:", report["drift_vs_golden"])
    for k, m in report["by_source"].items():
        print(k, {x: m[x] for x in ("requests", "latency_p50_s", "latency_p95_s", "manual_review_rate",
                                     "first_attempt_reject_rate", "error_rate")}, "alerts:", m["alerts"])


if __name__ == "__main__":
    main()
