"""Кэш результатов: LRU + TTL (перенесён из практической работы 13 и адаптирован к DocSum).

Ключ — SHA-256 от области доступа (владелец), хеша файла, задачи, нормализованного вопроса,
модели и версий промпта, правил, валидатора и конфигурации. Смена любой версии делает
старые записи недостижимыми. Кэшируются только принятые ответы (status = ok).
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict

from .rules import norm_text


def make_key(scope: str, doc_sha: str, task: str, question: str | None, versions: dict, extra: str = "") -> str:
    parts = [scope or "", doc_sha, task, norm_text(question or ""),
             str(versions.get("model")), versions["prompt"], versions["rules"], versions["validator"],
             versions["config"], extra]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


class LRUCache:
    def __init__(self, capacity=256, ttl_seconds=86400.0, clock=time.monotonic):
        self.capacity, self.ttl, self.clock = capacity, ttl_seconds, clock
        self._data: OrderedDict = OrderedDict()          # key -> (expires_at, value)
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = self.expired = 0

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            expires_at, value = item
            if self.clock() >= expires_at:
                del self._data[key]
                self.expired += 1
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key, value):
        with self._lock:
            self._data[key] = (self.clock() + self.ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)
                self.evictions += 1

    def __len__(self):
        return len(self._data)

    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def stats(self):
        return {"size": len(self), "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "expired": self.expired, "hit_rate": round(self.hit_rate, 3)}
