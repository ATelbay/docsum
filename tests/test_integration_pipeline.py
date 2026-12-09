"""Integration: конвейер целиком с MockLLM — сбои модели, map-reduce, retrieval, кэш, журнал, HITL-правила."""
import json

import pytest

from docsum import pipeline
from docsum.cache import LRUCache
from docsum.llm_client import MockLLM
from docsum.telemetry import RequestLog
from conftest import DOCS, FIX

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("mode,kind", [("hallucinate", "amount"), ("bad_page", "страниц"), ("bad_quote", "цитат"),
                                       ("bad_json", "JSON"), ("inject", "инструкц")])
def test_model_faults_go_to_manual_review(mode, kind, no_sleep):
    out = pipeline.run(FIX / "sample_contract.txt", MockLLM(mode), sleep=no_sleep)
    assert out.status == "needs_manual_review" and out.review_required
    assert out.attempts == 2 and len(out.rejected_attempts) == 2
    assert any(kind in e or (kind == "amount" and "9 999 999" in e) for e in out.errors)


def test_wrong_page_on_multipage_pdf(no_sleep):
    out = pipeline.run(DOCS / "D03_dogovor_arendy.pdf", MockLLM("wrong_page"), sleep=no_sleep)
    assert out.status == "needs_manual_review"
    assert any("не на стр." in e for e in out.errors)


def test_api_down_then_recovers(no_sleep):
    assert pipeline.run(FIX / "sample_contract.txt", MockLLM("down"), sleep=no_sleep).status == "api_unavailable"
    out = pipeline.run(FIX / "sample_contract.txt", MockLLM(fail_first=2), sleep=no_sleep)
    assert out.status == "ok" and out.usage["api_retries"] == 2


def test_long_document_uses_single_pass_by_default(no_sleep):
    """Порог map-reduce поднят до 150 000 символов по замерам (results/perf_mapreduce.json)."""
    out = pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", MockLLM(), sleep=no_sleep)
    assert out.mode == "single" and out.usage["llm_calls"] == 1


def test_map_reduce_long_document(no_sleep):
    m = MockLLM()
    out = pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", m, sleep=no_sleep, summary_mode="map_reduce")
    assert out.mode == "map_reduce" and out.status == "ok"
    assert m.calls == out.usage["llm_calls"] >= 3                       # несколько частей + reduce
    amounts = [x["value"] for x in out.result["fields"]["amounts"]]
    assert any("186 400 000" in a for a in amounts)
    assert all(s["pages"] and s["quote"] for s in out.result["summary"])


def test_reduce_failure_falls_back_to_part_summaries(no_sleep, monkeypatch):
    m = MockLLM()
    monkeypatch.setattr(MockLLM, "_reduce", staticmethod(lambda prompt: {"summary": [{"text": "x", "based_on": ["S999"]}]}))
    out = pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", m, sleep=no_sleep, summary_mode="map_reduce")
    assert out.status == "ok" and any("без этапа reduce" in w for w in out.warnings)


def test_qa_retrieval_on_long_document(no_sleep):
    out = pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", MockLLM(), task="qa",
                       question="Какой гарантийный срок на результат работ?", sleep=no_sleep)
    assert out.mode == "qa_retrieval" and out.status == "ok"
    assert 13 in out.result["pages"] and "24 месяца" in out.result["answer"]


def test_qa_small_document_uses_full_text(no_sleep):
    out = pipeline.run(FIX / "sample_contract.txt", MockLLM(), task="qa", question="Какая стоимость услуг?", sleep=no_sleep)
    assert out.mode == "qa_full" and "1 250 000" in out.result["answer"]


def test_empty_or_too_long_question_rejected(cfg):
    assert pipeline.run(FIX / "sample_contract.txt", MockLLM(), task="qa", question="").status == "rejected_input"
    out = pipeline.run(FIX / "sample_contract.txt", MockLLM(), task="qa", question="а" * 600)
    assert out.status == "rejected_input" and out.reason == "bad_question"


def test_cache_hit_skips_model_and_only_ok_is_cached(no_sleep):
    c = LRUCache()
    m = MockLLM()
    a = pipeline.run(FIX / "sample_contract.txt", m, cache=c, scope="alice", sleep=no_sleep)
    b = pipeline.run(FIX / "sample_contract.txt", m, cache=c, scope="alice", sleep=no_sleep)
    assert not a.cache_hit and b.cache_hit and m.calls == 1 and b.result == a.result
    assert b.usage["llm_calls"] == 0
    bad = MockLLM("hallucinate")
    pipeline.run(FIX / "sample_contract.txt", bad, cache=c, scope="bob", sleep=no_sleep)
    pipeline.run(FIX / "sample_contract.txt", bad, cache=c, scope="bob", sleep=no_sleep)
    assert bad.calls == 4                                                # отклонённый ответ не кэшируется


def test_outcome_has_versions_timings_and_log(tmp_path, no_sleep):
    log = RequestLog(tmp_path / "log.jsonl")
    out = pipeline.run(FIX / "sample_contract.txt", MockLLM(), log=log, user="alice", sleep=no_sleep)
    assert set(out.versions) >= {"app", "prompt", "rules", "validator", "config", "model"}
    assert {"extract", "prepare", "llm", "total"} <= set(out.timings)
    rec = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["status"] == "ok" and rec["versions"]["prompt"] == out.versions["prompt"]


def test_review_policy(no_sleep):
    contract = pipeline.run(FIX / "sample_contract.txt", MockLLM(), sleep=no_sleep)
    assert "документ с юридической силой: подтверждение обязательно" in contract.review_reasons
    letter = pipeline.run(DOCS / "D04_pismo_perenos.txt", MockLLM(), sleep=no_sleep)
    assert letter.status == "ok" and not letter.review_required
    inj = pipeline.run(DOCS / "D10_dogovor_injection.docx", MockLLM(), sleep=no_sleep)
    assert "в документе или вопросе найдены инструкции для модели" in inj.review_reasons


@pytest.mark.parametrize("enabled", [False, True])
def test_uncertain_list_triggers_review_only_if_configured(cfg, enabled):
    """Отметки модели «не удалось установить» по умолчанию показываются, но проверку не назначают."""
    cfg["review"]["uncertain_triggers_review"] = enabled
    out = pipeline.Outcome(status="ok", result={"doc_type": "письмо", "uncertain": ["подписи в тексте нет"]})
    reasons = pipeline.review_policy(out, cfg, "summary", injection=False, doc_warnings=[])
    assert (pipeline.REASON_UNCERTAIN in reasons) is enabled


def test_cli_returns_exit_codes(tmp_path):
    from docsum.__main__ import main
    assert main([str(FIX / "sample_contract.txt"), "--out", str(tmp_path / "r.json")]) == 0
    assert main([str(FIX / "sample_contract.txt"), "--mock-mode", "hallucinate"]) == 1
