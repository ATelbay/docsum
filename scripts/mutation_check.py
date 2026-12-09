"""Мутационная проверка набора тестов (методика практической работы 12, мутанты — под DocSum).

Каждый мутант — копия проекта с одним намеренно внесённым дефектом, который снимает одну
из мер безопасности или проверки качества. Мутант «убит», если хотя бы один тест, проходивший
на исходном коде, падает. Запуск: python scripts/mutation_check.py -> results/mutation_results.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MUTANTS = {
    "M1_no_quote_check": ("Цитата не проверяется",
                          [("docsum/validator.py", "    q = item.get(\"quote\") if isinstance(item, dict) else None\n",
                            "    return\n    q = item.get(\"quote\") if isinstance(item, dict) else None\n")]),
    "M2_amount_whole_doc": ("Сумма в поле сверяется со всем документом, а не с указанной страницей",
                            [("docsum/validator.py", "                    if not ctx.num_on(n, pgs):", "                    if not ctx.num_on(n, ctx.pages):")]),
    "M3_phone_not_masked": ("Телефон не маскируется перед отправкой",
                            [("docsum/rules.py", "    text = PHONE_RE.sub(\"[PHONE]\", text)\n", "")]),
    "M4_cache_rejected": ("В кэш попадают отклонённые ответы",
                          [("docsum/pipeline.py", "if cache is not None and status == \"ok\":", "if cache is not None:")]),
    "M5_bola": ("API не проверяет владельца задания",
                [("docsum/api.py", "if job is None or (job[\"owner\"] != u[\"name\"] and u[\"role\"] != \"reviewer\"):", "if job is None:")]),
    "M6_question_in_log": ("В журнал пишется текст вопроса (и снят фильтр полей журнала)",
                           [("docsum/telemetry.py", "        rec = {k: v for k, v in record.items() if k in ALLOWED}", "        rec = dict(record)"),
                            ("docsum/pipeline.py", '"question_len": len(question or "")}', '"question_len": len(question or ""), "question": question}')]),
    "M7_no_zipbomb_check": ("Нет проверки распакованного размера DOCX",
                            [("docsum/extractor.py", "        if total > limits[\"max_docx_uncompressed_mb\"] * 1024 * 1024:", "        if False:")]),
    "M8_injection_kept": ("Текст внедрённой инструкции считается опорой для проверки",
                          [("docsum/validator.py", "raw = {p: strip_injection(rules.mask_pii(t))", "raw = {p: rules.mask_pii(t)")]),
    "M9_contract_no_review": ("Договор не требует обязательной проверки",
                              [("docsum/pipeline.py", "    if task == \"summary\" and any(t in dtype for t in cfg[\"review\"][\"mandatory_doc_types\"]):",
                                "    if False:")]),
    "M10_doc_not_masked": ("Документ передаётся в промпт без маскирования ПДн",
                           [("docsum/prompt_builder.py", "    return \"\\n\".join(f\"[p.{c.page}] {rules.mask_pii(c.text)}\" for c in chunks)",
                             "    return \"\\n\".join(f\"[p.{c.page}] {c.text}\" for c in chunks)")]),
    "M11_retrieval_first_k": ("Retrieval берёт первые фрагменты без учёта вопроса",
                              [("docsum/retrieval.py", "    picked = [i for i in ranked[:top_k] if scores[i] > 0]", "    picked = list(range(min(top_k, len(chunks))))")]),
    "M12_retry_nonretryable": ("Повтор при неисправимой ошибке (нет CLI, нет входа)",
                               [("docsum/llm_client.py", "            if not e.retryable:\n                break\n", "")]),
    "M13_export_without_review": ("Экспорт без подтверждения проверяющего",
                                  [("docsum/api.py", "        if job[\"review_state\"] in (\"pending\", \"rejected\"):", "        if False:")]),
    "M14_date_not_checked": ("Даты в резюме не сверяются с текстом",
                             [("docsum/validator.py", "        if c and not ctx.date_on(c, pgs):\n            where_msg", "        if False:\n            where_msg")]),
}


def run_pytest(project: Path) -> dict:
    report = project / "junit.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={report}"],
                   cwd=project, capture_output=True, text=True)
    outcome = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        name = case.get("classname").split(".")[-1] + "::" + case.get("name")
        bad = case.find("failure") is not None or case.find("error") is not None
        outcome[name] = "failed" if bad else ("skipped" if case.find("skipped") is not None else "passed")
    return outcome


def copy_project(dst: Path):
    for part in ("docsum", "tests", "evaluation", "config", "results", "web", "pytest.ini"):
        src = ROOT / part
        if src.is_dir():
            shutil.copytree(src, dst / part, ignore=shutil.ignore_patterns("__pycache__", "raw", "*.log"))
        else:
            shutil.copy(src, dst / part)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base_dir = Path(tmp) / "base"
        copy_project(base_dir)
        base = run_pytest(base_dir)
        passed = {k for k, v in base.items() if v == "passed"}
        results = {}
        for mid, (desc, edits) in MUTANTS.items():
            d = Path(tmp) / mid
            copy_project(d)
            for rel, old, new in edits:
                f = d / rel
                s = f.read_text(encoding="utf-8")
                assert old in s, f"{mid}: фрагмент не найден в {rel}"
                f.write_text(s.replace(old, new, 1), encoding="utf-8")
            rel = ", ".join(sorted({e[0] for e in edits}))
            out = run_pytest(d)
            killers = sorted(k for k in passed if out.get(k) == "failed")
            results[mid] = {"description": desc, "file": rel, "killed": bool(killers), "n_killing_tests": len(killers),
                            "killing_tests": killers[:8],
                            "by_file": dict(Counter(k.split("::")[0] for k in killers))}
            print(f"{mid}: {'killed' if killers else 'SURVIVED'} by {len(killers)} tests")
    summary = {"tests_on_base": len(base), "passed_on_base": len(passed),
               "killed": sum(r["killed"] for r in results.values()), "mutants": len(results), "results": results}
    (ROOT / "results" / "mutation_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"killed {summary['killed']}/{summary['mutants']}")


if __name__ == "__main__":
    main()
