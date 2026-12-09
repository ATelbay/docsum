"""Доля результатов, направленных на проверку, при прежней и текущей политике (по сохранённым прогонам).

python scripts/review_policy_analysis.py -> results/review_policy_analysis.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from docsum import config  # noqa: E402
from monitoring_report import current_policy  # noqa: E402


def main():
    cfg = config.load()
    out = {}
    for tag in ("claude-haiku", "claude-opus", "gpt"):
        rows = {"summary": [], "qa": []}
        for f in sorted((ROOT / "results" / "raw" / tag).glob("D*.json")):
            o = json.loads(f.read_text(encoding="utf-8"))
            if o["status"] == "rejected_input":
                continue
            rows["qa" if "_qa" in f.name else "summary"].append((o["review_reasons"], current_policy(o, cfg)))
        res = {}
        for task, rs in rows.items():
            n = len(rs)
            res[task] = {"n": n, "review_before": sum(bool(a) for a, _ in rs), "review_now": sum(bool(b) for _, b in rs),
                         "reasons_now": dict(Counter(r for _, b in rs for r in b).most_common()),
                         "only_uncertain_before": sum(1 for a, b in rs if a and not b)}
        out[tag] = res
    p = ROOT / "results" / "review_policy_analysis.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for tag, r in out.items():
        s, q = r["summary"], r["qa"]
        print(f"{tag:13} резюме: {s['review_before']}/{s['n']} -> {s['review_now']}/{s['n']}; "
              f"вопросы: {q['review_before']}/{q['n']} -> {q['review_now']}/{q['n']}; причины: {s['reasons_now']}")


if __name__ == "__main__":
    main()
