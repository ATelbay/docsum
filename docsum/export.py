"""Экспорт проверенного результата в JSON и DOCX (требование F5)."""
from __future__ import annotations

import io

FIELD_NAMES = {"parties": "Стороны", "dates": "Даты", "amounts": "Суммы", "terms": "Сроки",
               "obligations": "Обязательства"}


def to_docx(job: dict, final: dict, reviewer_note: str) -> bytes:
    import docx
    from docx.shared import Pt

    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(12)
    d.add_heading("Резюме документа (DocSum)", level=1)
    d.add_paragraph(reviewer_note)
    if job["task"] == "qa":
        d.add_paragraph(f"Вопрос: {job.get('question') or ''}")
        d.add_paragraph(f"Ответ: {final.get('answer', '')} (стр. {', '.join(map(str, final.get('pages') or []))})")
    else:
        d.add_paragraph(f"Тип документа: {final.get('doc_type', '')}")
        d.add_heading("Резюме", level=2)
        for s in final.get("summary", []):
            d.add_paragraph(f"{s.get('text', '')} [стр. {', '.join(map(str, s.get('pages') or []))}]",
                            style="List Bullet")
        d.add_heading("Ключевые поля", level=2)
        t = d.add_table(rows=1, cols=3)
        t.style = "Table Grid"
        for cell, title in zip(t.rows[0].cells, ("Поле", "Значение", "Стр.")):
            cell.text = title
        for k, items in (final.get("fields") or {}).items():
            for it in items or []:
                row = t.add_row().cells
                row[0].text = FIELD_NAMES.get(k, k)
                row[1].text = str(it.get("value", ""))
                row[2].text = ", ".join(map(str, it.get("pages") or []))
        unc = [str(x) for x in final.get("uncertain") or [] if str(x).strip()]
        if unc:
            d.add_heading("Не удалось установить по тексту", level=2)
            for x in unc:
                d.add_paragraph(x, style="List Bullet")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
