"""Сводка тестов по уровням: python scripts/test_report.py -> results/test_summary.json (+ junit в results/)."""
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKERS = ["unit", "integration", "api", "security", "ai", "regression", "llm"]


def count(marker):
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", marker], cwd=ROOT,
                       capture_output=True, text=True)
    return sum(1 for ln in r.stdout.splitlines() if "::" in ln)


def main():
    junit = ROOT / "results" / "junit.xml"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}"], cwd=ROOT, capture_output=True, text=True)
    root = ET.parse(junit).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    s = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    by_file = {}
    for case in suite.iter("testcase"):
        f = case.get("classname").split(".")[-1] if "." in case.get("classname") else case.get("classname")
        by_file[f] = by_file.get(f, 0) + 1
    out = {"total": s["tests"], "passed": s["tests"] - s["failures"] - s["errors"] - s["skipped"],
           "failed": s["failures"] + s["errors"], "skipped": s["skipped"], "time_s": float(suite.get("time", 0)),
           "by_marker": {m: count(m) for m in MARKERS}, "by_file": by_file, "summary_line": r.stdout.strip().splitlines()[-1]}
    (ROOT / "results" / "test_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
