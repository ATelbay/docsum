"""Пересчёт стоимости в сохранённых результатах по токенам и тарифам API.

Ответы моделей не меняются и повторно не запрашиваются: стоимость каждого вызова считается одной формулой
llm_client.token_cost (вход × цена входа + чтение кэша × цена кэша + запись в кэш × цена записи + выход ×
цена выхода) по тарифам из config/docsum.json -> prices_usd_per_mtok. Для каждой записи сохраняются две оценки:

* cost_usd — как измерено: все входные токены, включая служебный контекст CLI;
* cost_api_usd — без обвязки CLI: из входа (и из кэшированного входа) вычитаются служебные токены,
  измеренные на минимальном запросе (results/perf_overhead_tokens.json, по числу вызовов); запись в кэш
  служебного контекста тоже не учитывается. Так стоил бы тот же запрос через API.

Записи хранят сумму токенов по вызовам, поэтому стоимость считается по среднему вызову (порог длинного
контекста применяется к среднему запросу; в наборе все запросы далеко от порогов 100 и 272 тыс.).
Во время основной оценки кэшированные токены не сохранялись, поэтому для неё весь вход считается по цене
входа (верхняя оценка).

    python scripts/recost.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docsum import config  # noqa: E402
from docsum.llm_client import prices_for, token_cost  # noqa: E402

RES = ROOT / "results"
CFG = config.load()
OVER = {k: v["median_input_tokens"] for k, v in
        json.loads((RES / "perf_overhead_tokens.json").read_text(encoding="utf-8"))["models"].items()}
MODEL_BY_NAME = {k: v.get("model") for k, v in CFG["llm"]["models"].items()}
NAME_BY_MODEL = {v: k for k, v in MODEL_BY_NAME.items() if v}


def costs(u: dict, model: str, name: str) -> dict:
    """Стоимость записи usage (несколько вызовов модели) — по среднему вызову, чтобы порог длинного контекста
    применялся к одному запросу, а не к сумме."""
    calls = int(u.get("llm_calls", 1) or 0)
    if not calls:
        return {"cost_usd": 0.0, "cost_api_usd": 0.0}
    prices = prices_for(CFG, model)
    inp, out = u.get("input_tokens", 0), u.get("output_tokens", 0)
    cached, write = u.get("cached_input_tokens", 0), u.get("cache_write_input_tokens", 0)
    measured = token_cost(prices, inp / calls, out / calls, cached / calls, write / calls)
    api_in = max(inp / calls - OVER[name], 0)
    api_cached = max(cached / calls - OVER[name], 0)
    api = token_cost(prices, api_in, out / calls, api_cached)
    return {"cost_usd": round(measured * calls, 6), "cost_api_usd": round(api * calls, 6)}


def patch_usage(u: dict, model: str, name: str):
    if u is not None and "input_tokens" in u:
        u.update(costs(u, model, name))


def recost_eval(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    name, model = d["llm"], d.get("model")
    if name not in OVER:
        return None
    for rec in d["docs"] + d["qa"]:
        patch_usage(rec.get("usage"), model, name)
    llm_docs = [x for x in d["docs"] if x["status"] in ("ok", "needs_manual_review")]
    us = [x["usage"] for x in llm_docs + d["qa"]]
    a = d["aggregate"]
    a["cost_usd_equivalent"] = round(sum(u["cost_usd"] for u in us), 4)
    a["cost_api_estimate_usd"] = round(sum(u["cost_api_usd"] for u in us), 4)
    a["tokens"]["cli_overhead_input"] = sum(u.get("llm_calls", 0) for u in us) * OVER[name]
    a["tokens"]["cached_input"] = sum(u.get("cached_input_tokens", 0) for u in us)
    a["cost_method"] = ("токены × тариф API (config prices_usd_per_mtok); cost_api_estimate_usd — без служебных "
                        f"токенов CLI ({OVER[name]} на вызов, results/perf_overhead_tokens.json)")
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    raw = RES / "raw" / d["tag"]
    for f in raw.glob("*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        patch_usage(r.get("usage"), model, name)
        f.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    return name, a["cost_usd_equivalent"], a["cost_api_estimate_usd"]


def recost_perf(fname: str):
    p = RES / fname
    d = json.loads(p.read_text(encoding="utf-8"))
    for r in d["rows"]:
        if "input_tokens" in r and r.get("model") in OVER:
            u = {"llm_calls": r.get("llm_calls", 1), "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"]}
            r.update(costs(u, MODEL_BY_NAME[r["model"]], r["model"]))
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def recost_log(fname: str):
    p = RES / fname
    lines = []
    for line in p.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        model = ((r.get("versions") or {}).get("model") or "").split(":")[-1]
        if model in NAME_BY_MODEL and NAME_BY_MODEL[model] in OVER:
            patch_usage(r.get("usage"), model, NAME_BY_MODEL[model])
        lines.append(json.dumps(r, ensure_ascii=False))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    for f in sorted(RES.glob("eval_*.json")):
        res = recost_eval(f)
        if res:
            print(f"{f.name}: как измерено ${res[1]}, без обвязки CLI ${res[2]}")
    for f in ("perf_mapreduce.json", "perf_retrieval.json"):
        recost_perf(f)
    recost_log("demo_api_log.jsonl")
    print("ok")


if __name__ == "__main__":
    main()
