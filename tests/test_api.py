"""API: загрузка, статусы, доступ к чужим объектам, лимиты, очередь проверки, экспорт."""
import json

import pytest

from conftest import DOCS, FIX, auth

pytestmark = pytest.mark.api

ALICE, BOB, LAWYER = auth("demo-alice"), auth("demo-bob"), auth("demo-lawyer")


def upload(client, path, who=ALICE, **data):
    with open(path, "rb") as f:
        return client.post("/api/jobs", headers=who, files={"file": (path.name, f)},
                           data={"task": "summary", "model": "mock", **data})


def test_health_is_public_and_auth_required(make_api):
    c, _ = make_api()
    assert c.get("/api/health").json()["status"] == "ok"
    assert c.get("/api/jobs").status_code == 401
    assert c.get("/api/jobs", headers=auth("wrong")).status_code == 401


def test_upload_and_result(make_api):
    c, _ = make_api()
    r = upload(c, FIX / "sample_contract.txt")
    assert r.status_code == 202
    j = c.get(f"/api/jobs/{r.json()['job_id']}", headers=ALICE).json()
    assert j["status"] == "ok" and j["review_state"] == "pending" and j["outcome"]["result"]["summary"]


def test_bola_other_user_gets_404_reviewer_sees(make_api):
    c, _ = make_api()
    jid = upload(c, FIX / "sample_contract.txt").json()["job_id"]
    for path in (f"/api/jobs/{jid}", f"/api/jobs/{jid}/source", f"/api/jobs/{jid}/export"):
        assert c.get(path, headers=BOB).status_code == 404
    assert c.get(f"/api/jobs/{jid}", headers=LAWYER).status_code == 200
    assert c.get("/api/jobs", headers=BOB).json() == []


@pytest.mark.parametrize("name,data,code", [
    ("x.exe", {}, 415), ("a.txt", {"model": "gpt-99"}, 400), ("a.txt", {"task": "qa", "question": "а" * 501}, 422),
    ("a.txt", {"task": "translate"}, 400)])
def test_input_validation(make_api, tmp_path, name, data, code):
    c, _ = make_api()
    p = tmp_path / name
    p.write_text("Договор. Стоимость 100 тенге.", encoding="utf-8")
    assert upload(c, p, **data).status_code == code


def test_file_size_limit_413(make_api, tmp_path):
    c, _ = make_api(**{"limits.max_file_mb": 1})
    p = tmp_path / "big.txt"
    p.write_bytes(b"a" * (1024 * 1024 + 10))
    assert upload(c, p).status_code == 413


def test_rate_limit_429(make_api):
    c, _ = make_api(**{"api.rate_limit_per_minute": 2})
    codes = [upload(c, FIX / "sample_contract.txt").status_code for _ in range(3)]
    assert codes == [202, 202, 429]
    assert upload(c, FIX / "sample_contract.txt", who=BOB).status_code == 202    # лимит у каждого свой


def test_daily_token_budget_429(make_api):
    c, _ = make_api(**{"api.daily_token_budget": 10})
    assert upload(c, FIX / "sample_contract.txt").status_code == 202
    assert upload(c, FIX / "sample_contract.txt").status_code == 429


def test_budget_rechecked_before_model_call(make_api, monkeypatch):
    """Задания идут параллельно: бюджет мог закончиться, пока задание стояло в очереди."""
    c, app = make_api(**{"api.daily_token_budget": 1000})
    calls = iter([0, 10**6])                                   # при приёме — 0, перед вызовом модели — исчерпан
    monkeypatch.setattr(app.state.store, "tokens_today", lambda owner: next(calls))
    jid = upload(c, FIX / "sample_contract.txt").json()["job_id"]
    j = c.get(f"/api/jobs/{jid}", headers=ALICE).json()
    assert j["status"] == "rejected_input" and j["outcome"]["reason"] == "budget"


def test_upload_rejected_by_content_length_before_reading(make_api, tmp_path):
    c, _ = make_api(**{"limits.max_file_mb": 1})
    p = tmp_path / "big.txt"
    p.write_bytes(b"a" * (2 * 1024 * 1024))
    r = upload(c, p)
    assert r.status_code == 413 and "content-security-policy" in r.headers


def test_review_flow_and_export_gate(make_api):
    c, app = make_api()
    jid = upload(c, FIX / "sample_contract.txt").json()["job_id"]
    assert c.get(f"/api/jobs/{jid}/export", headers=ALICE).status_code == 409        # ждёт проверки
    assert c.get("/api/review/queue", headers=ALICE).status_code == 403
    assert [x["id"] for x in c.get("/api/review/queue", headers=LAWYER).json()] == [jid]
    assert c.post(f"/api/jobs/{jid}/review", headers=ALICE, json={"decision": "approve"}).status_code == 403
    assert c.post(f"/api/jobs/{jid}/review", headers=LAWYER, json={"decision": "approve"}).json()["review_state"] == "approved"
    assert c.post(f"/api/jobs/{jid}/review", headers=LAWYER, json={"decision": "approve"}).status_code == 409
    r = c.get(f"/api/jobs/{jid}/export", headers=ALICE)
    assert r.status_code == 200 and "lawyer" in r.json()["note"]
    d = c.get(f"/api/jobs/{jid}/export?fmt=docx", headers=ALICE)
    assert d.headers["content-type"].startswith("application/vnd.openxmlformats") and d.content[:2] == b"PK"
    fb = (app.state.store.dir / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(fb[0])["decision"] == "approve"


def test_reject_is_saved_to_feedback_and_unprocessed_job_cannot_be_reviewed(make_api, tmp_path):
    c, app = make_api()
    jid = upload(c, FIX / "sample_contract.txt").json()["job_id"]
    r = c.post(f"/api/jobs/{jid}/review", headers=LAWYER, json={"decision": "reject", "comment": "неверная сумма"})
    assert r.json()["review_state"] == "rejected"
    rec = json.loads((app.state.store.dir / "feedback.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["decision"] == "reject" and rec["comment"] == "неверная сумма" and rec["model_output"]["summary"]
    p = tmp_path / "scan.pdf"
    p.write_bytes(b"not a pdf")                                  # документ не обработан -> проверять нечего
    bad = upload(c, p).json()["job_id"]
    assert c.get(f"/api/jobs/{bad}", headers=LAWYER).json()["status"] == "rejected_input"
    resp = c.post(f"/api/jobs/{bad}/review", headers=LAWYER, json={"decision": "edit", "edited": {"summary": []}})
    assert resp.status_code == 409


def test_manual_review_requires_edit_and_validator_notes(make_api, monkeypatch):
    import docsum.api as api_mod
    from docsum import llm_client
    monkeypatch.setattr(api_mod, "make_client", lambda name, cfg: llm_client.MockLLM("hallucinate"))
    c2, _ = make_api()                                    # заглушка с выдуманной суммой -> needs_manual_review
    jid = upload(c2, FIX / "sample_contract.txt").json()["job_id"]
    j = c2.get(f"/api/jobs/{jid}", headers=LAWYER).json()
    assert j["status"] == "needs_manual_review" and j["outcome"]["draft"]
    assert c2.post(f"/api/jobs/{jid}/review", headers=LAWYER, json={"decision": "approve"}).status_code == 409
    assert c2.post(f"/api/jobs/{jid}/review", headers=LAWYER, json={"decision": "reject"}).status_code == 422
    edited = j["outcome"]["draft"]
    res = c2.post(f"/api/jobs/{jid}/review", headers=LAWYER, json={"decision": "edit", "edited": edited}).json()
    assert res["review_state"] == "edited" and any("9 999 999" in n for n in res["notes"])


def test_security_headers_and_static(make_api):
    c, _ = make_api()
    r = c.get("/")
    assert r.status_code == 200 and "DocSum" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"


def test_metrics_for_reviewer_only(make_api):
    c, _ = make_api()
    upload(c, FIX / "sample_contract.txt")
    upload(c, DOCS / "D12_skan_bez_teksta.pdf")
    assert c.get("/api/metrics", headers=ALICE).status_code == 403
    m = c.get("/api/metrics", headers=LAWYER).json()
    assert m["requests"] == 2 and m["status"] == {"ok": 1, "rejected_input": 1}
