"""Поиск релевантных фрагментов для вопроса (этап retrieval схемы RAG из СРМ 1).

BM25 по фрагментам документа, без внешних библиотек. Слова приводятся к грубой
основе (первые 5 букв), чтобы «оплаты», «оплату», «оплата» совпадали.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .rules import norm_text

STOP = {"какой", "какая", "какие", "каков", "какова", "когда", "сколько", "кто", "что", "где", "почему",
        "ли", "в", "на", "по", "и", "или", "для", "это", "этот", "договор", "документ", "документе",
        "what", "when", "which", "who", "is", "the", "of", "and", "for", "in", "on", "does", "how", "much"}


def tokens(text: str) -> list[str]:
    return [w[:5] for w in re.findall(r"[a-zа-я0-9]+", norm_text(text)) if len(w) > 2 and w not in STOP]


def bm25_scores(chunks, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    docs = [tokens(c.text) for c in chunks]
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n, 1)
    df = Counter(t for d in docs for t in set(d))
    q = tokens(query)
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / max(avgdl, 1)))
        scores.append(s)
    return scores


def select(chunks, query: str, top_k: int = 4) -> list:
    """top_k лучших фрагментов в исходном порядке документа. Пустой список, если совпадений нет."""
    scores = bm25_scores(chunks, query)
    ranked = sorted(range(len(chunks)), key=lambda i: -scores[i])
    picked = [i for i in ranked[:top_k] if scores[i] > 0]
    return [chunks[i] for i in sorted(picked)]
