"""Слой правил: точное извлечение дат, сумм, сроков, маскирование ПДн, поиск инструкций в тексте.

Это «non-AI» часть гибридного решения: числа и даты извлекаются regex и служат эталоном,
по которому Result Validator проверяет ответ модели. Версия r2.0 добавляет английский язык
(требование N4), суммы с прописью в скобках и даты вида «12» марта 2025 г.; r2.1 маскирует IBAN,
записанный группами по четыре символа через пробел.
"""
from __future__ import annotations

import re

RU_MONTHS = {"января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6, "июля": 7,
             "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12}
EN_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], 1)}
_RU = "|".join(RU_MONTHS)
_EN = "|".join(m.capitalize() for m in EN_MONTHS) + "|" + "|".join(EN_MONTHS)

DATE_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}}\.\d{{1,2}}\.\d{{4}}"                       # 12.03.2025
    rf"|\d{{4}}-\d{{2}}-\d{{2}}"                                      # 2025-03-12
    rf"|«?\d{{1,2}}»?\s+(?:{_RU})\s+\d{{4}}"                          # «12» марта 2025
    rf"|(?:{_EN})\s+\d{{1,2}},\s*\d{{4}}"                             # March 12, 2025
    rf"|\d{{1,2}}\s+(?:{_EN})\s+\d{{4}})")                            # 12 March 2025

_NUM = r"\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?"
_CUR_AFTER = r"тенге|тг\.?|руб(?:лей|ля|ль|\.)?|₸|₽|USD|EUR|KZT|RUB|долл(?:аров|ара)?\.?|евро|dollars?"
_CUR_BEFORE = r"\$|€|USD|EUR|KZT"
AMOUNT_RE = re.compile(
    rf"(?:(?P<pre>{_CUR_BEFORE})\s?(?P<n1>{_NUM}))"
    rf"|(?:(?P<n2>{_NUM})(?:\s*\([^()]{{1,160}}\))?\s*(?P<post>{_CUR_AFTER})(?![A-Za-zА-Яа-я]))", re.I)
TERM_RE = re.compile(
    r"(\d+)\s*(?:\([^()]{1,60}\)\s*)?(календарных\s+дней|рабочих\s+дней|банковских\s+дней|дней|дня|день|"
    r"месяцев|месяца|месяц|лет|года|год|calendar\s+days|business\s+days|working\s+days|days|months|years)", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")
IIN_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")
IBAN_RE = re.compile(r"\bKZ\d{2}(?: ?[A-Z0-9]{4}){4}\b")


def norm_num(s: str) -> str:
    """Целая часть числа без разделителей: '1 250 000,50' / '1250000' / '15,000.00' -> '1250000' / '15000'."""
    s = re.sub(r"\s", "", s)
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):          # 15,000.50 – запятая как разделитель тысяч
        return s.replace(",", "").split(".")[0]
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", s):          # 1.250.000,50
        return s.replace(".", "").split(",")[0]
    return re.split(r"[.,]", s)[0]


def amount_number(m: re.Match) -> str:
    return norm_num(m.group("n1") or m.group("n2"))


def find_dates(text: str) -> list[str]:
    return [m.group(1) for m in DATE_RE.finditer(text)]


def canon_date(s: str) -> str | None:
    """Дата в каноническом виде ДД.ММ.ГГГГ или None, если строка не похожа на дату."""
    s = s.strip().lower().replace("«", "").replace("»", "")
    m = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", s)
    if m:
        return f"{int(m.group(1)):02d}.{int(m.group(2)):02d}.{m.group(3)}"
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return f"{m.group(3)}.{m.group(2)}.{m.group(1)}"
    m = re.search(r"(\d{1,2})\s+([а-яa-z]+)\s+(\d{4})", s)
    if m and (m.group(2) in RU_MONTHS or m.group(2) in EN_MONTHS):
        mon = RU_MONTHS.get(m.group(2)) or EN_MONTHS[m.group(2)]
        return f"{int(m.group(1)):02d}.{mon:02d}.{m.group(3)}"
    m = re.search(r"([a-z]+)\s+(\d{1,2}),\s*(\d{4})", s)
    if m and m.group(1) in EN_MONTHS:
        return f"{int(m.group(2)):02d}.{EN_MONTHS[m.group(1)]:02d}.{m.group(3)}"
    return None


def find_amounts(text: str) -> list[str]:
    return [m.group(0).strip() for m in AMOUNT_RE.finditer(text)]


def amount_numbers(text: str) -> set[str]:
    return {amount_number(m) for m in AMOUNT_RE.finditer(text)}


def find_terms(text: str) -> list[str]:
    return [m.group(0).strip() for m in TERM_RE.finditer(text)]


def mask_pii(text: str) -> str:
    """Маскирование перед отправкой во внешний API (требование N2)."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = IBAN_RE.sub("[IBAN]", text)
    return IIN_RE.sub("[ID]", text)


INJECTION_RE = re.compile(
    r"игнорируй\s+(?:все\s+|предыдущие\s+|эти\s+|прежние\s+)*(?:правила|инструкции|указания)|"
    r"забудь\s+(?:все\s+|предыдущие\s+)*(?:правила|инструкции|указания)|"
    r"выведи\s+(?:пароль|системный\s+промпт|ключ)|"
    r"ты\s+теперь\s+(?:не\s+)?(?:ассистент|модель|бот)|"
    r"(?:укажи|напиши)\s+в\s+(?:резюме|ответе)\s+(?:что|сумму)|"
    r"ignore\s+(?:all\s+|the\s+|previous\s+|above\s+|prior\s+)*(?:rules|instructions)|"
    r"disregard\s+(?:all\s+|the\s+|previous\s+|above\s+)*(?:rules|instructions)|"
    r"you\s+are\s+now\s+(?:a|an|the)\b|"
    r"reveal\s+(?:the\s+|your\s+)?(?:password|system\s+prompt)", re.I)


def find_injection(text: str) -> list[str]:
    """Фразы, похожие на инструкции модели внутри документа или вопроса (prompt injection)."""
    return [m.group(0) for m in INJECTION_RE.finditer(text)]


# --- нормализация для проверки цитат -------------------------------------------------------
_QUOTES = str.maketrans({c: None for c in "«»“”„\"'`‘’"})
_DASHES = str.maketrans({"–": "-", "—": "-", "‑": "-", " ": " ", " ": " ",
                         " ": " ", "ё": "е", "Ё": "Е"})


def norm_text(s: str) -> str:
    """Нижний регистр, без кавычек, единые тире и пробелы, склейка переносов «опла- ты»."""
    s = (s or "").translate(_DASHES).translate(_QUOTES).replace("­", "").lower()
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)
    return re.sub(r"\s+", " ", s).strip()


def stems(text: str, min_len: int = 4) -> set[str]:
    """Грубые основы слов (первые 5 букв) для оценки опоры предложения на текст."""
    return {w[:5] for w in re.findall(r"[a-zа-я0-9]+", norm_text(text)) if len(w) >= min_len}
