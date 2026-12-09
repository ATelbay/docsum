"""Замеры производительности DocSum (этап 5). Результаты: results/perf_<эксперимент>.json.

python scripts/bench.py local        # время стадий собственного кода (MockLLM), 30 повторов, cProfile
python scripts/bench.py overhead     # накладные расходы запуска CLI: время вызова vs время API (Claude Haiku)
python scripts/bench.py overhead_tokens  # служебные входные токены CLI у трёх моделей (для оценки стоимости через API)
python scripts/bench.py cache        # промах/попадание кэша на реальной модели + моделирование нагрузки
python scripts/bench.py retrieval    # вопросы к 24-страничному договору: весь текст vs BM25-фрагменты
python scripts/bench.py mapreduce    # резюме 24-страничного договора: один проход vs map-reduce
python scripts/bench.py queue        # пропускная способность очереди при 1/2/4 обработчиках (задержка модели 2 с)
python scripts/bench.py coldstart    # холодный старт API
"""
from __future__ import annotations

import cProfile
import hashlib
import json
import pstats
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from docsum import config, pipeline  # noqa: E402
from docsum.cache import LRUCache  # noqa: E402
from docsum.llm_client import ClaudeCLI, MockLLM, make_client  # noqa: E402

DOCS = ROOT / "evaluation" / "docs"
RES = ROOT / "results"
CFG = config.load()


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def save(name, data):
    data = {"experiment": name, "date": time.strftime("%Y-%m-%d %H:%M"), "machine": machine(), **data}
    (RES / f"perf_{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=1)[:3000])


def machine():
    import platform
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        cpu = platform.processor()
    return {"cpu": cpu, "os": platform.platform(), "python": platform.python_version()}


def local(reps=30):
    docs = {"D04 (TXT, 1 стр.)": "D04_pismo_perenos.txt", "D05 (DOCX)": "D05_otchet_kvartal.docx",
            "D01 (PDF, 3 стр.)": "D01_dogovor_uslug.pdf", "D11 (PDF, 24 стр.)": "D11_dogovor_podryada_24str.pdf"}
    out = {}
    for name, f in docs.items():
        runs = [pipeline.run(DOCS / f, MockLLM(), cfg=CFG).timings for _ in range(reps + 2)][2:]   # 2 прогрева
        out[name] = {st: {"median_ms": round(statistics.median(r[st] for r in runs) * 1000, 2),
                          "p95_ms": round(pct([r[st] for r in runs], 0.95) * 1000, 2)}
                     for st in ("extract", "prepare", "llm", "validate_and_merge", "total")}
    prof = cProfile.Profile()
    prof.enable()
    for _ in range(10):
        pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", MockLLM(), cfg=CFG)
    prof.disable()
    st = pstats.Stats(prof).sort_stats("cumulative")
    top = []
    for (fn, line, func), (cc, nc, tt, ct, callers) in sorted(st.stats.items(), key=lambda x: -x[1][3])[:40]:
        if "docsum" in fn or "subprocess" in fn:
            top.append({"func": f"{Path(fn).name}:{func}", "cum_ms_per_run": round(ct * 100, 2), "calls_per_run": nc // 10})
    save("local", {"reps": reps, "stages": out, "profile_D11_top": top[:12],
                   "note": "MockLLM вместо модели: измеряется только собственный код конвейера"})


def overhead(n=5):
    c = ClaudeCLI("claude-haiku-5-5", "low")
    rows = []
    for _ in range(n):
        t, meta = c.complete_meta('Верни JSON {"ok": true}')
        rows.append({"wall_s": meta["latency_s"], "api_s": meta["api_latency_s"],
                     "overhead_s": round(meta["latency_s"] - meta["api_latency_s"], 3),
                     "in": meta["input_tokens"], "out": meta["output_tokens"]})
    save("overhead", {"model": "claude-haiku-5-5", "calls": rows,
                      "median_overhead_s": statistics.median(r["overhead_s"] for r in rows),
                      "median_wall_s": statistics.median(r["wall_s"] for r in rows)})


def overhead_tokens(n=3):
    """Служебные входные токены CLI: минимальный запрос с ответом в несколько токенов. Всё, что сверх
    нескольких токенов самого запроса, добавляет обвязка (системный промпт и описание среды CLI);
    через API этих токенов нет. Используется для оценки стоимости «без обвязки CLI» (scripts/recost.py)."""
    rows = {}
    for name in ("claude-haiku", "claude-opus", "gpt"):
        c = make_client(name, CFG)
        calls = []
        for _ in range(n):
            _, meta = c.complete_meta('Верни JSON {"ok": true}')
            calls.append({k: meta.get(k) for k in ("input_tokens", "cached_input_tokens", "output_tokens", "cost_usd",
                                                    "latency_s")})
        rows[name] = {"model": c.model, "calls": calls,
                      "median_input_tokens": statistics.median(x["input_tokens"] for x in calls)}
    save("overhead_tokens", {"prompt": 'Верни JSON {"ok": true}', "models": rows})


def cache_exp():
    cache = LRUCache(CFG["cache"]["capacity"], CFG["cache"]["ttl_s"])
    rows = []
    for f in ("D04_pismo_perenos.txt", "D06_reglament.pdf", "D02_dogovor_postavki.docx"):
        for attempt in ("miss", "hit"):
            o = pipeline.run(DOCS / f, make_client("claude-haiku", CFG), cfg=CFG, cache=cache, scope="bench")
            rows.append({"doc": f, "expected": attempt, "cache_hit": o.cache_hit, "status": o.status,
                         "total_s": o.timings["total"], "tokens": o.usage.get("input_tokens", 0) + o.usage.get("output_tokens", 0)})
    sim = simulate_cache()
    save("cache", {"model": "claude-haiku-5-5", "real": rows, "simulation": sim,
                   "note": "попадание считается при повторе того же файла тем же пользователем с той же версией промпта и модели"})


def simulate_cache(n=1000, seed=42):
    """Поток из n запросов: с вероятностью r — повтор уже обработанного документа тем же пользователем
    (повторное открытие, повторный экспорт), иначе — новый документ. Время обработки нового документа
    берётся из распределения, измеренного при оценке Claude Haiku; попадание в кэш — 0,01 с."""
    ev = json.loads((RES / "eval_claude-haiku.json").read_text(encoding="utf-8"))
    pool = [(d["time_s"], d["usage"]["input_tokens"] + d["usage"]["output_tokens"]) for d in ev["docs"] if d["status"] == "ok"]
    out = {}
    for r in (0.1, 0.3, 0.5):
        rng = random.Random(seed)
        seen, cache, t_no, t_c, tok_no, tok_c, hits = [], LRUCache(256, 86400), 0.0, 0.0, 0, 0, 0
        for i in range(n):
            if seen and rng.random() < r:
                key = seen[len(seen) - min(int(rng.paretovariate(1.1)), len(seen))]   # недавние повторяются чаще
            else:
                key = f"doc{i}"; seen.append(key)
            t, tok = pool[int(hashlib.md5(key.encode()).hexdigest(), 16) % len(pool)]   # детерминированно
            t_no += t; tok_no += tok
            if cache.get(key) is None:
                cache.put(key, 1); t_c += t; tok_c += tok
            else:
                t_c += 0.01; hits += 1
        out[f"repeat_share={r}"] = {"hit_rate": round(hits / n, 3), "mean_latency_no_cache_s": round(t_no / n, 2),
                                    "mean_latency_cache_s": round(t_c / n, 2), "tokens_saved_share": round(1 - tok_c / tok_no, 3)}
    return out


def cachesim():
    data = json.loads((RES / "perf_cache.json").read_text(encoding="utf-8"))
    data.pop("simulation_500_requests", None)
    data["simulation"] = simulate_cache()
    data.pop("experiment", None); data.pop("date", None); data.pop("machine", None)
    save("cache", data)


def retrieval():
    rows = []
    qs = ["Какой гарантийный срок на результат работ?", "Какова цена договора?", "Какой процент гарантийного удержания?"]
    exp = ["24 месяца", "186 400 000", "5%"]
    for model in ("claude-haiku",):
        for mode in ("full", "retrieval"):
            for q, e in zip(qs, exp):
                o = pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", make_client(model, CFG), task="qa",
                                 question=q, cfg=CFG, qa_mode=mode)
                ans = (o.result or {}).get("answer", "")
                rows.append({"model": model, "mode": o.mode, "q": q, "status": o.status, "answer": ans[:160],
                             "correct": e.replace(" ", "") in ans.replace(" ", "").replace(" ", ""),
                             "pages": (o.result or {}).get("pages"), "total_s": o.timings["total"],
                             "input_tokens": o.usage.get("input_tokens"), "output_tokens": o.usage.get("output_tokens"),
                             "cost_usd": o.usage.get("cost_usd")})
    save("retrieval", {"rows": rows})


def mapreduce():
    rows = []
    for model in ("claude-haiku", "claude-opus"):
        for mode in ("single", "map_reduce"):
            o = pipeline.run(DOCS / "D11_dogovor_podryada_24str.pdf", make_client(model, CFG), cfg=CFG, summary_mode=mode)
            res = o.result or {}
            text = " ".join(s.get("text", "") for s in res.get("summary", [])).replace(" ", "")
            facts = ["186400000", "240календарныхдней", "24месяца", "5%", "0,05%"]
            rows.append({"model": model, "mode": o.mode, "status": o.status, "total_s": o.timings["total"],
                         "llm_calls": o.usage.get("llm_calls"), "input_tokens": o.usage.get("input_tokens"),
                         "output_tokens": o.usage.get("output_tokens"), "cost_usd": o.usage.get("cost_usd"),
                         "attempts": o.attempts, "summary_sentences": len(res.get("summary", [])),
                         "key_facts_in_summary": [f for f in facts if f in text], "warnings": o.warnings})
    save("mapreduce", {"rows": rows})


def queue(n_jobs=8, delay=2.0):
    rows = []
    for workers in (1, 2, 4):
        t0 = time.perf_counter()

        def job(_):
            pipeline.run(DOCS / "D04_pismo_perenos.txt", MockLLM(latency_s=delay), cfg=CFG)
            return time.perf_counter() - t0          # ожидание в очереди + обработка

        with ThreadPoolExecutor(max_workers=workers) as ex:
            lats = list(ex.map(job, range(n_jobs)))
        wall = time.perf_counter() - t0
        rows.append({"workers": workers, "jobs": n_jobs, "wall_s": round(wall, 2),
                     "throughput_per_min": round(n_jobs / wall * 60, 1),
                     "mean_wait_plus_service_s": round(statistics.mean(lats), 2), "max_s": round(max(lats), 2)})
    save("queue", {"model_latency_s": delay, "rows": rows,
                   "note": "задержка модели имитируется MockLLM(latency_s); ограничение — лимиты подписки/API провайдера"})


def coldstart():
    code = ("import time; t=time.perf_counter(); import os; os.environ['DOCSUM_NO_APP']='1'; "
            "from docsum.api import create_app; import tempfile; a=create_app(data_dir=tempfile.mkdtemp()); "
            "t1=time.perf_counter(); from fastapi.testclient import TestClient; c=TestClient(a); "
            "H={'Authorization':'Bearer demo-alice'}; "
            "f=open('evaluation/docs/D04_pismo_perenos.txt','rb'); t2=time.perf_counter(); "
            "r=c.post('/api/jobs', headers=H, files={'file':('d.txt',f)}, data={'model':'mock'}); t3=time.perf_counter(); "
            "f=open('evaluation/docs/D04_pismo_perenos.txt','rb'); "
            "r=c.post('/api/jobs', headers=H, files={'file':('d.txt',f)}, data={'model':'mock'}); t4=time.perf_counter(); "
            "print(round(t1-t,3), round(t3-t2,3), round(t4-t3,3))")
    rows = []
    for _ in range(5):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
        a, b, c = map(float, r.stdout.split())
        rows.append({"import_and_create_app_s": a, "first_request_s": b, "second_request_s": c})
    save("coldstart", {"rows": rows, "median_import_s": statistics.median(r["import_and_create_app_s"] for r in rows)})


if __name__ == "__main__":
    exp = sys.argv[1] if len(sys.argv) > 1 else "local"
    {"local": local, "overhead": overhead, "overhead_tokens": overhead_tokens, "cache": cache_exp, "retrieval": retrieval, "mapreduce": mapreduce,
     "queue": queue, "coldstart": coldstart, "cachesim": cachesim}[exp]()
