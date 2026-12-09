"""Unit: retrieval (BM25), кэш LRU+TTL, промпт, клиенты подписочных CLI (без реальных вызовов)."""
import json
import subprocess

import pytest

from docsum import cache, config, llm_client, prompt_builder, retrieval
from docsum.extractor import Chunk

pytestmark = pytest.mark.unit

CH = [Chunk(1, 1, "Цена договора 186 400 000 тенге."), Chunk(2, 5, "Гарантийный срок составляет 24 месяца."),
      Chunk(3, 9, "Подрядчик ведёт журнал работ."), Chunk(4, 12, "Гарантийное удержание 5% от стоимости акта.")]
V = {"model": "mock:mock-1", "prompt": "p2.0", "rules": "r2.0", "validator": "v2.0", "config": "abc"}


def test_bm25_selects_relevant_chunk_in_document_order():
    sel = retrieval.select(CH, "Какой гарантийный срок?", top_k=2)
    assert [c.page for c in sel] == [5, 12]
    assert retrieval.select(CH, "цвет автомобиля", top_k=2) == []


def test_cache_key_depends_on_versions_scope_question():
    k = cache.make_key("alice", "sha", "qa", "Какой срок?", V)
    assert k == cache.make_key("alice", "sha", "qa", "  какой   СРОК? ", V)          # нормализация вопроса
    assert k != cache.make_key("bob", "sha", "qa", "Какой срок?", V)                 # другой владелец
    assert k != cache.make_key("alice", "sha", "qa", "Какой срок?", dict(V, prompt="p2.1"))
    assert k != cache.make_key("alice", "sha", "qa", "Какой срок?", dict(V, model="claude-cli:x"))
    assert k != cache.make_key("alice", "sha", "qa", "Какой срок?", V, extra='{"review": 1}')  # правила проверки


def test_lru_eviction_and_ttl():
    now = [0.0]
    c = cache.LRUCache(capacity=2, ttl_seconds=10, clock=lambda: now[0])
    c.put("a", 1); c.put("b", 2); c.get("a"); c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.evictions == 1
    now[0] = 11
    assert c.get("a") is None and c.expired == 1


def test_qa_prompt_uses_qa_schema_and_masks_question():
    p = prompt_builder.build(CH, task="qa", question="Мой e-mail ivan@mail.kz, какой срок?")
    assert '"answer"' in p and '"summary"' not in p
    assert "ivan@mail.kz" not in p and "[EMAIL]" in p
    assert "<question>\n" in p


PRICES = {"input": 4.0, "output": 20.0, "cached_input": 0.2}


def test_claude_cli_parse_and_errors():
    c = llm_client.ClaudeCLI("claude-opus-5-5", prices=PRICES)
    ok = json.dumps({"result": "{}", "is_error": False, "total_cost_usd": 0.5, "duration_api_ms": 900,
                     "usage": {"input_tokens": 3, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000,
                               "output_tokens": 50}, "modelUsage": {"claude-opus-5-5": {}}})
    text, meta = c.parse(ok, "", 0, 1.2)
    assert text == "{}" and meta["input_tokens"] == 1103 and meta["cached_input_tokens"] == 1000
    # стоимость по токенам и тарифу, а не total_cost_usd из CLI: 103×4 + 1000×0,2 + 50×20 = 1612 $/1 млн
    assert meta["cost_usd"] == pytest.approx(0.001612)
    with pytest.raises(llm_client.LLMError) as e:
        c.parse(json.dumps({"is_error": True, "result": "Please run /login"}), "", 1, 0.1)
    assert e.value.retryable is False


def test_codex_cli_parse_jsonl():
    c = llm_client.CodexCLI(prices={"input": 8.0, "output": 40.0, "cached_input": 0.4})
    out = "\n".join(json.dumps(x) for x in [
        {"type": "thread.started"}, {"type": "item.completed", "item": {"type": "agent_message", "text": "{\"a\":1}"}},
        {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 7,
                                             "reasoning_output_tokens": 5}}])
    text, meta = c.parse(out, "", 0, 2.0)
    # рассуждение уже входит в output_tokens и второй раз не прибавляется: 40×8 + 60×0,4 + 7×40 = 624 $/1 млн
    assert text == '{"a":1}' and meta["input_tokens"] == 100 and meta["output_tokens"] == 7
    assert meta["cost_usd"] == pytest.approx(0.000624)
    assert llm_client.CodexCLI().parse(out, "", 0, 2.0)[1]["cost_usd"] is None      # без тарифа — неизвестно
    with pytest.raises(llm_client.LLMError):
        c.parse(json.dumps({"type": "turn.failed", "error": {"message": "x"}}), "", 1, 0.1)


def test_token_cost_cache_read_and_write():
    pr = {"input": 4.0, "output": 20.0, "cached_input": 0.2, "cache_write": 5.0}
    # 1000 обычных × 4 + 500 чтения × 0,2 + 500 записи × 5 + 100 выхода × 20 = 8600 $/1 млн
    assert llm_client.token_cost(pr, 2000, 100, cached_input_tokens=500, cache_write_tokens=500) == pytest.approx(0.0086)
    assert llm_client.token_cost(pr, 10.5, 0) == pytest.approx(0.000042)              # средний вызов — без округления


def test_first_attempt_reject_ignores_map_reduce_calls():
    from docsum import monitoring
    recs = [{"status": "ok", "attempts": 4, "mode": "map_reduce", "rejected": 0, "timings": {"total": 1}},
            {"status": "ok", "attempts": 2, "mode": "single", "rejected": 1, "timings": {"total": 1}},
            {"status": "ok", "attempts": 4, "mode": "map_reduce", "timings": {"total": 1}}]      # старая запись
    m = monitoring.summarize(recs, {"first_attempt_reject_rate": 0.5})
    assert m["first_attempt_reject_rate"] == round(1 / 3, 3)


def test_token_cost_long_context_and_config_prices():
    cfg = config.load()
    haiku = llm_client.prices_for(cfg, "claude-haiku-5-5")
    assert llm_client.token_cost(haiku, 100_000, 10_000) == pytest.approx(0.015)    # 0,1 млн × $0,10 + 0,01 млн × $0,50
    assert llm_client.token_cost(haiku, 200_000, 0) == pytest.approx(0.10)          # >100 тыс.: $0,50 за 1 млн
    for name, spec in cfg["llm"]["models"].items():                                  # у каждой реальной модели есть тариф
        if spec["provider"] != "mock":
            assert llm_client.prices_for(cfg, spec["model"]), name
    assert llm_client.make_client("gpt", cfg).prices["output"] == 40.0


def test_claude_cli_drops_vertex_and_api_key_env(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["env"], seen["cmd"], seen["cwd"] = kw["env"], cmd, kw["cwd"]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"result": "{}", "usage": {}}), "")
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setattr(llm_client.shutil, "which", lambda b: "/usr/bin/" + b)
    monkeypatch.setattr(llm_client.subprocess, "run", fake_run)
    llm_client.ClaudeCLI("claude-opus-5-5").complete("prompt")
    assert "CLAUDE_CODE_USE_VERTEX" not in seen["env"] and "ANTHROPIC_API_KEY" not in seen["env"]
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""                    # инструменты отключены
    assert "docsum-llm-" in seen["cwd"]                                             # пустая временная папка


def test_missing_cli_is_not_retried():
    calls = []
    c = llm_client.ClaudeCLI(binary="no-such-binary-xyz")
    with pytest.raises(llm_client.LLMError):
        llm_client.call_with_retry_meta(c, "p", attempts=3, sleep=calls.append)
    assert calls == []                                                               # без пауз и повторов


def test_retry_backoff_delays():
    delays = []
    m = llm_client.MockLLM(fail_first=2)
    text, meta = llm_client.call_with_retry_meta(m, prompt_builder.build(CH), sleep=delays.append)
    assert delays == [0.5, 1.0] and meta["retries"] == 2


def test_psi_detects_drift():
    from docsum import monitoring
    ref = [1, 1, 2, 3, 3, 2, 1, 5]
    assert monitoring.psi(ref, ref, [1, 3, 10, 20]) < 0.01
    assert monitoring.psi(ref, [25, 30, 22, 40, 24, 21, 26, 35], [1, 3, 10, 20]) > 0.25
