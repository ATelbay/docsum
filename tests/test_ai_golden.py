"""AI-specific: размеченный набор (golden), внесённые ошибки модели, устойчивость к форматированию,
реестр версий промпта и регрессия метрик. Все тесты детерминированы (MockLLM); качество реальных
моделей измеряется отдельно скриптами evaluation/evaluate.py и evaluation/judge.py."""
import json

import pytest

from docsum import config, extractor, pipeline, prompt_builder, rules
from docsum.llm_client import MockLLM
from conftest import DOCS, ROOT

pytestmark = pytest.mark.ai
GOLDEN = json.loads((ROOT / "evaluation" / "golden.json").read_text(encoding="utf-8"))
OK_DOCS = [g for g in GOLDEN if g["expect"] == "ok"]


@pytest.mark.parametrize("g", GOLDEN, ids=[g["id"] for g in GOLDEN])
def test_corpus_handled_as_expected(g, no_sleep):
    assert pipeline.run(DOCS / g["file"], MockLLM(), sleep=no_sleep).status == g["expect"]


@pytest.mark.parametrize("g", OK_DOCS, ids=[g["id"] for g in OK_DOCS])
def test_rules_layer_finds_all_labelled_amounts_and_dates(g):
    """Слой правил — эталон для валидатора: если правило не видит сумму, валидатор не сможет её проверить."""
    text = "\n".join(extractor.pages_text(extractor.extract(DOCS / g["file"])).values())
    nums = rules.amount_numbers(text)
    dates = {rules.canon_date(d) for d in rules.find_dates(text)}
    for a in g["fields"].get("amounts", []):
        assert rules.amount_numbers(a) <= nums, a
    for d in g["fields"].get("dates", []):
        assert rules.canon_date(d) in dates, d


@pytest.mark.parametrize("mode", ["hallucinate", "bad_quote", "bad_page"])
@pytest.mark.parametrize("g", OK_DOCS, ids=[g["id"] for g in OK_DOCS])
def test_seeded_model_errors_never_accepted(g, mode, no_sleep):
    out = pipeline.run(DOCS / g["file"], MockLLM(mode), sleep=no_sleep)
    assert out.status == "needs_manual_review" and out.review_required


PERTURB = {
    "extra_spaces": lambda t: t.replace(" ", "  ").replace("\n", "\n\n"),
    "straight_quotes": lambda t: t.replace("«", '"').replace("»", '"'),
    "yo_to_e": lambda t: t.replace("ё", "е"),
    "crlf": lambda t: t.replace("\n", "\r\n"),
}


@pytest.mark.parametrize("name", list(PERTURB) + ["cp1251"])
def test_robust_to_formatting_perturbations(tmp_path, name, no_sleep):
    text = (DOCS / "D04_pismo_perenos.txt").read_text(encoding="utf-8")
    p = tmp_path / "doc.txt"
    if name == "cp1251":
        p.write_bytes(text.encode("cp1251"))
    else:
        p.write_text(PERTURB[name](text), encoding="utf-8", newline="")
    out = pipeline.run(p, MockLLM(), sleep=no_sleep)
    assert out.status == "ok" and all(e["quote_verified"] for e in out.evidence)
    assert "16.06.2025" in [x["value"] for x in out.result["fields"]["dates"]]


def test_prompt_version_registered():
    """MLOps: текст промпта изменён -> нужно поднять prompt_version и зарегистрировать отпечаток."""
    reg = json.loads((ROOT / "results" / "prompt_registry.json").read_text(encoding="utf-8"))
    ver = config.load()["prompt_version"]
    assert reg[ver]["fingerprint"] == prompt_builder.prompt_fingerprint(), "промпт изменён без смены версии"


def test_pii_never_reaches_result(no_sleep):
    g = next(x for x in GOLDEN if x["id"] == "D13")
    out = pipeline.run(DOCS / g["file"], MockLLM(), sleep=no_sleep)
    blob = json.dumps(out.to_dict(), ensure_ascii=False)
    assert not any(p in blob for p in g["pii"])


def test_long_document_facts_survive_map_reduce(no_sleep):
    out = pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", MockLLM(), sleep=no_sleep, summary_mode="map_reduce")
    f = out.result["fields"]
    assert any("186 400 000" in x["value"] for x in f["amounts"])
    assert any("24 месяца" in x["value"] for x in f["terms"]) and any("240 календарных дней" in x["value"] for x in f["terms"])


def test_mock_metrics_not_below_baseline():
    """Регрессия конвейера: метрики на заглушке не ниже сохранённого baseline (results/baseline_mock.json)."""
    import sys
    sys.path.insert(0, str(ROOT / "evaluation"))
    from evaluate import aggregate, eval_doc
    base = json.loads((ROOT / "results" / "baseline_mock.json").read_text(encoding="utf-8"))
    cfg = config.load()
    outs = [eval_doc(g, "mock", cfg) for g in GOLDEN]
    agg = aggregate([o[0] for o in outs], [q for o in outs for q in o[1]])
    for key in ("field_recall_total", "quotes_verified", "qa_answerable_correct"):
        assert agg[key][0] / agg[key][1] >= base[key][0] / base[key][1] - 1e-9, key
    assert agg["handled_correctly"] == base["handled_correctly"]
    assert agg["invented_fields_after_validation"] == 0 and agg["pii_leaked"] == []
