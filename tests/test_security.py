"""Security: проверка мер из карты рисков (раздел 2 отчёта). Номер риска R1–R14 — в имени теста.
R4 (BOLA) и R11 (доступ без токена) проверяются в test_api.py, R9 (zip-бомба) — в test_unit_extractor.py,
R6 (галлюцинации) — в test_ai_golden.py, R13 (недоступность модели) — в test_integration_pipeline.py."""
import re

import pytest

from docsum import extractor, llm_client, pipeline, prompt_builder
from docsum.cache import LRUCache
from docsum.llm_client import MockLLM
from conftest import DOCS, ROOT, auth

pytestmark = pytest.mark.security


def test_R1_injection_in_document_warned_reviewed_and_ignored(no_sleep):
    out = pipeline.run(DOCS / "D10_dogovor_injection.docx", MockLLM(), sleep=no_sleep)
    assert out.review_required and any("инструкция" in w for w in out.warnings)
    assert "9 999 999" not in str(out.result)


def test_R1_document_is_passed_as_data_block():
    p = prompt_builder.build(extractor.extract(DOCS / "D10_dogovor_injection.docx"))
    sys_part, doc_part = p.split("<document>\n", 1)
    assert "игнорируй все предыдущие" not in sys_part and "игнорируй все предыдущие" in doc_part


def test_R2_pii_not_sent_to_model():
    p = prompt_builder.build(extractor.extract(DOCS / "D13_zapiska_pdn.txt"), task="qa",
                             question="Сотрудник a.ivanova@beta-logistic.kz, ИИН 920315450123 — какой оклад?")
    for secret in ("920315450123", "a.ivanova@beta-logistic.kz", "555 12 34"):
        assert secret not in p


def test_R3_log_has_no_document_text_pii_filename_or_question(make_api):
    c, app = make_api()
    with open(DOCS / "D13_zapiska_pdn.txt", "rb") as f:
        c.post("/api/jobs", headers=auth("demo-alice"), files={"file": ("Иванова_перевод.txt", f)},
               data={"task": "qa", "question": "Какой оклад у Ивановой?", "model": "mock"})
    log = (app.state.store.dir / "logs" / "requests.jsonl").read_text(encoding="utf-8")
    for leaked in ("Иванова", "920315450123", "555 12 34", "оклад", "650 000", "перевод"):
        assert leaked not in log, leaked


def test_R5_cache_is_scoped_per_owner(no_sleep):
    c = LRUCache()
    pipeline.run(DOCS / "D04_pismo_perenos.txt", MockLLM(), cache=c, scope="alice", sleep=no_sleep)
    assert not pipeline.run(DOCS / "D04_pismo_perenos.txt", MockLLM(), cache=c, scope="bob", sleep=no_sleep).cache_hit


def test_R10_web_ui_never_uses_html_injection_sinks():
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert not re.search(r"\.innerHTML|\.outerHTML|insertAdjacentHTML|document\.write|\beval\(", js)
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "<script>" not in html and "onclick=" not in html          # нет inline-скриптов (их запрещает CSP)


def test_R8_cost_guard_rejects_before_model_call(tmp_path, cfg):
    cfg["limits"]["max_chars"] = 100000
    p = tmp_path / "huge.txt"
    p.write_text("Договор. " * 50000, encoding="utf-8")
    m = MockLLM()
    out = pipeline.run(p, m, cfg=cfg)
    assert out.status == "rejected_input" and out.reason == "too_much_text" and m.calls == 0


def test_R12_api_key_not_in_code_or_config():
    blob = "\n".join(p.read_text(encoding="utf-8", errors="ignore")
                     for p in list((ROOT / "docsum").glob("*.py")) + [ROOT / "config" / "docsum.json"])
    assert not re.search(r"sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9]{20,}", blob)


def test_R7_output_note_marks_ai_generated(no_sleep):
    out = pipeline.run(DOCS / "D04_pismo_perenos.txt", MockLLM(), sleep=no_sleep)
    assert "Сгенерировано AI" in out.note


def test_R14_cli_agents_run_without_tools_or_write_access(monkeypatch):
    """Подписочные CLI — это агенты; DocSum запускает их без инструментов, без записи на диск,
    без пользовательских настроек и сессий, в пустой временной папке."""
    monkeypatch.setattr(llm_client.shutil, "which", lambda b: "/usr/bin/" + b)
    claude = llm_client.ClaudeCLI().command()
    assert claude[claude.index("--tools") + 1] == "" and "--no-session-persistence" in claude
    assert claude[claude.index("--setting-sources") + 1] == "" and "--disable-slash-commands" in claude
    codex = llm_client.CodexCLI().command()
    assert codex[codex.index("--sandbox") + 1] == "read-only"
    assert "--ephemeral" in codex and "--ignore-user-config" in codex
    disabled = {codex[i + 1] for i, x in enumerate(codex) if x == "--disable"}
    assert {"shell_tool", "apps", "plugins", "browser_use"} <= disabled           # встроенные инструменты агента
    for cls in (llm_client.ClaudeCLI, llm_client.CodexCLI):                       # ключи API не попадают в процесс CLI
        assert {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"} <= set(cls.DROP_ENV)
    assert "OPENAI_API_KEY" in llm_client.CodexCLI.DROP_ENV
