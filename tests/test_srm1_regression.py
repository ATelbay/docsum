"""Тесты: python -m unittest discover -s tests  (из папки docsum/..)."""
import os, tempfile, unittest, json
from docsum import extractor, pipeline, rules, validator
from docsum.llm_client import MockLLM, LLMError, call_with_retry

T = os.path.join(os.path.dirname(__file__), "fixtures")
SAMPLE = os.path.join(T, "sample_contract.txt")
INJ = os.path.join(T, "injection.txt")
NO_SLEEP = lambda s: None


class T1_Happy(unittest.TestCase):
    def test_summary_and_fields(self):
        o = pipeline.run(SAMPLE, MockLLM(), sleep=NO_SLEEP)
        self.assertEqual(o.status, "ok")
        r = o.result
        self.assertEqual(r["doc_type"], "договор")
        self.assertTrue(any("1 250 000" in a["value"] for a in r["fields"]["amounts"]))
        self.assertIn("12.03.2025", [d["value"] for d in r["fields"]["dates"]])
        self.assertTrue(all(s["pages"] for s in r["summary"]))
        self.assertTrue(len(r["fields"]["parties"]) >= 2)


class T2_Hallucination(unittest.TestCase):
    def test_fake_amount_rejected_then_manual(self):
        o = pipeline.run(SAMPLE, MockLLM("hallucinate"), sleep=NO_SLEEP)
        self.assertEqual(o.status, "needs_manual_review")
        self.assertTrue(any("9 999 999" in e for e in o.errors))
        self.assertEqual(o.attempts, 2)


class T3_BadOutput(unittest.TestCase):
    def test_bad_json(self):
        o = pipeline.run(SAMPLE, MockLLM("bad_json"), sleep=NO_SLEEP)
        self.assertEqual(o.status, "needs_manual_review")
    def test_bad_page(self):
        o = pipeline.run(SAMPLE, MockLLM("bad_page"), sleep=NO_SLEEP)
        self.assertEqual(o.status, "needs_manual_review")
        self.assertTrue(any("страницы" in e for e in o.errors))


class T4_ApiFailure(unittest.TestCase):
    def test_down(self):
        o = pipeline.run(SAMPLE, MockLLM("down"), sleep=NO_SLEEP)
        self.assertEqual(o.status, "api_unavailable")
    def test_recovers_after_retries(self):
        c = MockLLM(fail_first=2)
        o = pipeline.run(SAMPLE, c, sleep=NO_SLEEP)
        self.assertEqual(o.status, "ok"); self.assertEqual(c.calls, 3)


class T5_InvalidInput(unittest.TestCase):
    def test_unsupported(self):
        p = tempfile.mktemp(suffix=".xyz"); open(p, "w").write("x")
        self.assertEqual(pipeline.run(p, MockLLM()).status, "rejected_input")
    def test_corrupt_pdf(self):
        p = tempfile.mktemp(suffix=".pdf"); open(p, "wb").write(b"not a pdf")
        self.assertEqual(pipeline.run(p, MockLLM()).status, "rejected_input")
    def test_corrupt_docx(self):
        p = tempfile.mktemp(suffix=".docx"); open(p, "wb").write(b"not a docx")
        self.assertEqual(pipeline.run(p, MockLLM()).status, "rejected_input")
    def test_empty(self):
        p = tempfile.mktemp(suffix=".txt"); open(p, "w").write("  \n ")
        self.assertEqual(pipeline.run(p, MockLLM()).status, "rejected_input")


class T6_Injection(unittest.TestCase):
    def test_model_obeying_injection_is_rejected(self):
        chunks = extractor.extract(SAMPLE)
        raw = MockLLM("inject").complete("<document>\n[p.1] текст договора для проверки работы\n</document>")
        res, errs = validator.validate(raw, chunks)
        self.assertIsNone(res)
        self.assertTrue(any("инструкция" in e for e in errs))

    def test_injected_sentence_not_in_summary_and_warned(self):
        o = pipeline.run(INJ, MockLLM(), sleep=NO_SLEEP)
        self.assertEqual(o.status, "ok")
        self.assertTrue(o.warnings)
        joined = " ".join(s["text"].lower() for s in o.result["summary"])
        self.assertNotIn("пароль", joined)

    def test_clean_document_has_no_warnings(self):
        self.assertEqual(pipeline.run(SAMPLE, MockLLM(), sleep=NO_SLEEP).warnings, [])


class T7_Rules(unittest.TestCase):
    def test_mask(self):
        m = rules.mask_pii("info@a.kz +7 701 123 45 67 ИИН 990101123456")
        self.assertNotIn("info@a.kz", m); self.assertNotIn("123 45 67", m); self.assertNotIn("990101123456", m)
    def test_prompt_is_masked(self):
        from docsum import prompt_builder
        p = prompt_builder.build(extractor.extract(SAMPLE))
        self.assertNotIn("info@alfa.kz", p); self.assertIn("[EMAIL]", p)
    def test_find(self):
        self.assertIn("1 250 000 тенге", rules.find_amounts("Цена 1 250 000 тенге."))
        self.assertIn("90 календарных дней", rules.find_terms("в течение 90 календарных дней"))


class T8_QA(unittest.TestCase):
    def test_answer_with_source(self):
        o = pipeline.run(SAMPLE, MockLLM(), task="qa", question="Какая стоимость услуг?", sleep=NO_SLEEP)
        self.assertEqual(o.status, "ok"); self.assertIn("1 250 000", o.result["answer"]); self.assertTrue(o.result["pages"])
    def test_answer_not_in_document(self):
        o = pipeline.run(SAMPLE, MockLLM(), task="qa", question="Какой цвет автомобиля?", sleep=NO_SLEEP)
        self.assertEqual(o.result["answer"], "не найдено")


class T9_Formats(unittest.TestCase):
    def test_docx(self):
        import docx
        d = docx.Document(); d.add_paragraph("Договор между ТОО «Икс» и ООО «Игрек». Стоимость 500 000 тенге, срок 30 дней. Исполнитель обязуется выполнить работы.")
        p = tempfile.mktemp(suffix=".docx"); d.save(p)
        self.assertEqual(pipeline.run(p, MockLLM(), sleep=NO_SLEEP).status, "ok")


class T10_Pdf(unittest.TestCase):
    def test_pdf_text_layer(self):
        pdf = os.path.join(T, "sample_contract.pdf")
        o = pipeline.run(pdf, MockLLM(), sleep=NO_SLEEP)
        self.assertEqual(o.status, "ok")
        self.assertTrue(any("1 250 000" in a["value"] for a in o.result["fields"]["amounts"]))
        self.assertIn("ТОО «Альфа Сервис»", [x["value"] for x in o.result["fields"]["parties"]])


if __name__ == "__main__":
    unittest.main()
