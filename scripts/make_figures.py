"""Рисунки для отчёта и презентации (results/figures/*.png). Чёрно-белый стиль отчёта СРМ 1.

python scripts/make_figures.py            # все рисунки по текущим результатам
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)
for f in ("/System/Library/Fonts/Supplemental/Times New Roman.ttf",
          "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.0, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})
INK, GRAY, LIGHT = "#000000", "#8a8a8a", "#ffffff"
MODELS = [("claude-haiku", "Claude Haiku 5.5", INK, None), ("claude-opus", "Claude Opus 5.5", GRAY, None),
          ("gpt", "GPT-6.2 Astra", LIGHT, "////")]


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------------- примитивы схем
def box(ax, x, y, w, h, text, fs=12, bold=False, dashed=False, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", lw=1.6,
                                ec=INK, fc=fill, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)
    return (x, y, w, h)


def arrow(ax, p1, p2, text=None, rad=0.0, fs=10.5, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=INK,
                                 connectionstyle=f"arc3,rad={rad}", ls=ls, shrinkA=2, shrinkB=2))
    if text:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.12, text, ha="center", va="bottom", fontsize=fs,
                bbox=dict(fc="white", ec="none", pad=0.5), zorder=6)


def canvas(w, h, size=(12, 6)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("figure", name)


# ------------------------------------------------------------------------- схемы
def fig_mlops():
    fig, ax = canvas(16, 7.2, (13, 5.9))
    ts = load("test_summary.json")
    top = [("Эталонный набор\n13 документов,\nразметка", 0.2), ("Версии\nкод, промпт p2.1,\nконфиг, хеши", 2.85),
           (f"CI: тесты\n{ts['passed'] if ts else ''} pytest,\nмутанты", 5.5), ("Оценка\nevaluate.py +\nLLM-судья", 8.15),
           ("Release gate\nпороги метрик\nСРМ 1", 10.8), ("Развёртывание\nDocker + API\n+ веб-форма", 13.45)]
    for i, (t, x) in enumerate(top):
        box(ax, x, 4.6, 2.35, 1.9, t, fs=11.5)
        if i:
            arrow(ax, (x - 0.3, 5.55), (x, 5.55))
    bottom = [("Мониторинг\nжурнал JSONL, p95,\nручная проверка, PSI", 11.0), ("Оповещение\nпорог превышен", 7.6),
              ("Проверяющий\nисправления\n(HITL)", 4.2), ("feedback.jsonl\nкандидаты в\nэталонный набор", 0.8)]
    for i, (t, x) in enumerate(bottom):
        box(ax, x, 0.7, 2.9, 1.9, t, fs=11.5)
        if i:
            arrow(ax, (x + 3.3, 1.65), (x + 2.9, 1.65))
    arrow(ax, (14.6, 4.6), (12.9, 2.6))
    arrow(ax, (2.25, 2.6), (1.4, 4.6))
    ax.text(14.05, 3.45, "откат: прежняя\nверсия по\nманифесту", fontsize=10.5, ha="left")
    arrow(ax, (11.95, 6.5), (11.95, 7.15), rad=0.0, ls="--")
    ax.text(12.15, 7.0, "FAIL → выпуск остановлен", fontsize=10.5, ha="left", va="center")
    save(fig, "fig01_mlops_pipeline.png")


def fig_architecture():
    fig, ax = canvas(16, 9.2, (13, 7.4))
    box(ax, 0.2, 7.3, 3.2, 1.4, "Веб-форма: менеджер\nи проверяющий\n(HTML + JS, CSP)", fs=11.5)
    box(ax, 4.6, 7.3, 6.4, 1.4, "Backend API (FastAPI)\nаутентификация, лимиты, BOLA-проверка,\nочередь заданий, экспорт", fs=11.5)
    box(ax, 12.2, 7.3, 3.6, 1.4, "Хранилище SQLite\nдокументы, задания,\nрешения", fs=11)
    arrow(ax, (3.4, 8.0), (4.6, 8.0)); arrow(ax, (11.0, 8.0), (12.2, 8.0))
    ax.add_patch(Rectangle((0.2, 2.25), 15.6, 4.3, fill=False, ls="--", lw=1.2))
    ax.text(0.35, 6.25, "Document Service (pipeline.run)", fontsize=12, fontweight="bold")
    stages = [("Extractor\nпроверка файла,\nтекст, страницы", 0.5), ("Retrieval\nBM25 для вопросов;\nmap-reduce", 3.55),
              ("Prompt Builder\nпромпт p2.1,\nмаскирование ПДн", 6.6), ("LLM Client\nmock · Claude ·\nGPT · API", 9.65),
              ("Result Validator\nцитаты, суммы, даты\nпо страницам", 12.7)]
    for i, (t, x) in enumerate(stages):
        box(ax, x, 3.9, 2.75, 1.85, t, fs=11)
        if i:
            arrow(ax, (x - 0.3, 4.82), (x, 4.82))
    box(ax, 3.55, 2.45, 2.75, 1.1, "Кэш LRU+TTL", fs=11)
    box(ax, 12.7, 2.45, 2.75, 1.1, "Explain + HITL-\nправила", fs=11)
    arrow(ax, (14.07, 3.9), (14.07, 3.55))
    arrow(ax, (7.8, 7.3), (7.8, 6.55), "задание")
    box(ax, 5.4, 0.2, 3.6, 1.4, "Подписки: claude -p,\ncodex exec\n(API — в эксплуатации)", fs=10.5, dashed=True)
    arrow(ax, (11.0, 3.9), (7.2, 1.6))
    box(ax, 13.0, 0.2, 2.8, 1.4, "Журнал JSONL\n→ мониторинг", fs=11)
    arrow(ax, (14.4, 2.45), (14.4, 1.6))
    box(ax, 9.5, 0.2, 3.3, 1.4, "Очередь проверки:\nпринять / исправить /\nотклонить", fs=10.5)
    arrow(ax, (13.4, 2.45), (11.6, 1.6))
    save(fig, "fig02_architecture.png")


def fig_trust():
    fig, ax = canvas(16, 7.4, (13, 6.0))
    box(ax, 0.2, 2.8, 2.8, 1.6, "Пользователь\n(браузер)", fs=12)
    box(ax, 4.6, 2.8, 3.3, 1.6, "Backend API\n+ конвейер", fs=12, bold=True)
    box(ax, 4.6, 0.2, 3.3, 1.5, "Хранилище\nдокументов и журнала", fs=11)
    box(ax, 10.6, 2.8, 3.4, 1.6, "Внешняя LLM\n(провайдер)", fs=12)
    box(ax, 4.6, 5.4, 3.3, 1.5, "Содержимое документа\n(недоверенные данные)", fs=11, dashed=True)
    arrow(ax, (3.0, 3.85), (4.6, 3.85), "файл, вопрос")
    arrow(ax, (4.6, 3.3), (3.0, 3.3), "результат, цитаты")
    arrow(ax, (7.9, 3.85), (10.6, 3.85), "промпт (ПДн замаскированы)")
    arrow(ax, (10.6, 3.3), (7.9, 3.3), "ответ (недоверенный)")
    arrow(ax, (6.25, 2.8), (6.25, 1.7))
    arrow(ax, (6.25, 5.4), (6.25, 4.4), ls="--")
    for x, lab in ((3.8, "ГД1"), (9.25, "ГД3")):
        ax.plot([x, x], [0.1, 7.2], ls=":", lw=2, color=INK, zorder=1)
        ax.text(x + 0.1, 7.0, lab, fontsize=12, fontweight="bold")
    ax.plot([4.3, 8.2], [1.95, 1.95], ls=":", lw=2, color=INK)
    ax.text(8.3, 1.85, "ГД2", fontsize=12, fontweight="bold")
    ax.plot([4.3, 8.2], [5.1, 5.1], ls=":", lw=2, color=INK)
    ax.text(8.3, 5.0, "ГД4", fontsize=12, fontweight="bold")
    ax.text(10.6, 1.4, "ГД5: ответ модели → интерфейс и экспорт\n(вывод только как текст, проверка человеком)",
            fontsize=11)
    save(fig, "fig03_trust_boundaries.png")


RISKS = [  # id, вероятность до, влияние до, вероятность после, влияние после
    ("R1", 4, 4, 2, 3), ("R2", 4, 5, 3, 4), ("R3", 3, 4, 1, 4), ("R4", 3, 5, 1, 5), ("R5", 2, 4, 1, 4),
    ("R6", 4, 5, 2, 4), ("R7", 4, 4, 3, 3), ("R8", 3, 3, 1, 3), ("R9", 2, 4, 1, 3), ("R10", 3, 4, 1, 3),
    ("R11", 3, 5, 2, 5), ("R12", 2, 5, 1, 5), ("R13", 3, 3, 2, 3), ("R14", 2, 5, 1, 4)]


def fig_risk_matrix():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, (title, li, ii) in zip(axes, (("До мер защиты", 1, 2), ("После мер защиты", 3, 4))):
        for l in range(1, 6):
            for i in range(1, 6):
                s = l * i
                shade = "#ffffff" if s < 6 else ("#e6e6e6" if s < 12 else ("#bdbdbd" if s < 16 else "#8f8f8f"))
                ax.add_patch(Rectangle((i - 0.5, l - 0.5), 1, 1, fc=shade, ec=INK, lw=0.8))
        cells = {}
        for r in RISKS:
            cells.setdefault((r[ii], r[li]), []).append(r[0])
        for (i, l), ids in cells.items():
            ax.text(i, l, "\n".join(", ".join(ids[k:k + 2]) for k in range(0, len(ids), 2)), ha="center",
                    va="center", fontsize=10.5, fontweight="bold")
        ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5)
        ax.set_xticks(range(1, 6)); ax.set_yticks(range(1, 6))
        ax.set_xlabel("Влияние (1–5)"); ax.set_ylabel("Вероятность (1–5)")
        ax.set_title(title, fontsize=14)
        ax.spines[["top", "right"]].set_visible(True)
    fig.text(0.5, -0.03, "Оттенок клетки: белый — низкий риск (< 6), светло-серый — средний (6–11), "
             "серый — высокий (12–15), тёмно-серый — критический (≥ 16)", ha="center", fontsize=11)
    save(fig, "fig04_risk_matrix.png")


def fig_hitl():
    fig, ax = canvas(16, 7.6, (13, 6.2))
    box(ax, 0.2, 5.6, 3.0, 1.5, "Ответ модели\n+ валидатор", fs=12)
    box(ax, 4.2, 5.6, 3.6, 1.5, "Правила проверки\n(review_policy)", fs=12, bold=True)
    arrow(ax, (3.2, 6.35), (4.2, 6.35))
    box(ax, 9.0, 5.85, 3.3, 1.2, "Проверка не\nобязательна", fs=11.5)
    box(ax, 13.0, 5.85, 2.8, 1.2, "Экспорт\nс пометкой AI", fs=11.5)
    arrow(ax, (7.8, 6.45), (9.0, 6.45))
    ax.text(8.4, 6.6, "нет\nпричин", fontsize=10, ha="center", va="bottom")
    arrow(ax, (12.3, 6.45), (13.0, 6.45))
    box(ax, 4.2, 2.9, 3.6, 1.6, "Очередь проверки\n(pending)", fs=12)
    arrow(ax, (6.0, 5.6), (6.0, 4.5), "есть причина")
    reasons = ("Причины проверки:\n• ответ не прошёл валидатор;\n• договор (юридическая сила);\n"
               "• инструкции в тексте;\n• низкая опора на источник;\n• страницы без текста.\n"
               "Отметки модели «не удалось\nустановить» только показываются")
    ax.text(0.2, 5.1, reasons, fontsize=10.5, va="top")
    box(ax, 9.0, 3.85, 3.3, 1.0, "Принять (approve)", fs=11.5)
    box(ax, 9.0, 2.65, 3.3, 1.0, "Исправить (edit)", fs=11.5)
    box(ax, 9.0, 1.45, 3.3, 1.0, "Отклонить (reject)", fs=11.5)
    for y in (4.35, 3.15, 1.95):
        arrow(ax, (7.8, 3.7), (9.0, y))
    box(ax, 13.0, 3.3, 2.8, 1.5, "Экспорт: «проверено:\nимя проверяющего»", fs=10.5)
    arrow(ax, (12.3, 4.35), (13.0, 4.2)); arrow(ax, (12.3, 3.15), (13.0, 3.7))
    box(ax, 13.0, 0.2, 2.8, 1.5, "feedback.jsonl →\nэталонный набор", fs=10.5)
    arrow(ax, (14.4, 3.3), (14.4, 1.7))
    ax.text(9.0, 0.95, "экспорт запрещён,\nпричина в истории", fontsize=10.5)
    ax.text(0.2, 1.75, "Исправления проверяет тот же\nвалидатор: расхождения не\nблокируют решение (последнее\n"
            "слово за человеком), но\nсохраняются как замечания.", fontsize=10.5, va="top")
    save(fig, "fig05_hitl.png")


# ------------------------------------------------------------------------- диаграммы по результатам
def hbars(ax, labels, series, xlabel, xmax=None, fmt="{:.0f}%"):
    """Горизонтальные сгруппированные столбцы; series: [(name, values, color, hatch)]."""
    n = len(series)
    h = 0.8 / n
    for k, (name, vals, color, hatch) in enumerate(series):
        ys = [i + (n - 1 - k) * h - 0.4 + h / 2 for i in range(len(labels))]
        ax.barh(ys, [v or 0 for v in vals], height=h * 0.9, color=color, edgecolor=INK, lw=1, hatch=hatch, label=name)
        for y, v in zip(ys, vals):
            if v is not None:
                ax.text(v + (xmax or max(x or 0 for x in vals)) * 0.01, y, fmt.format(v), va="center", fontsize=10.5)
            else:
                ax.text(1, y, "нет данных", va="center", fontsize=10)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    if xmax:
        ax.set_xlim(0, xmax)
    ax.grid(axis="x", color="#d9d9d9", lw=0.6); ax.set_axisbelow(True)


def fig_models():
    ev = {k: load(f"eval_{k}.json") for k, *_ in MODELS}
    jd = {k: load(f"judge_{k}.json") for k, *_ in MODELS}
    if not all(ev.values()):
        return
    r = lambda x: 100 * x[0] / x[1] if x and x[1] else None                          # noqa: E731
    metrics = [("Полнота ключевых полей", lambda a, j: r(a["field_recall_total"])),
               ("Ключевые факты в резюме", lambda a, j: r(a["key_fact_coverage"])),
               ("Утверждения подтверждены\n(LLM-судья)", lambda a, j: r(j["aggregate"]["supported"]) if j else None),
               ("Вопросы: ответ и страница", lambda a, j: r(a["qa_answerable_correct"])),
               ("Вопросы без ответа:\n«не найдено»", lambda a, j: r(a["qa_unanswerable_correct"])),
               ("Приняты с 1-й попытки", lambda a, j: 100 - r(a["first_attempt_rejected_docs"]))]
    series = [(name, [m(ev[k]["aggregate"], jd[k]) for _, m in metrics], c, h) for k, name, c, h in MODELS]
    fig, ax = plt.subplots(figsize=(12, 7))
    hbars(ax, [m for m, _ in metrics], series, "Доля, %", xmax=112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=11.5)
    save(fig, "fig08_model_quality.png")
    # время
    fig, ax = plt.subplots(figsize=(12, 5))
    for row, (k, name, c, h) in enumerate(MODELS):
        t = [d["time_s"] for d in ev[k]["docs"] if d["status"] == "ok"]
        ax.scatter(t, [row] * len(t), s=70, color=c, edgecolor=INK, lw=1, hatch=h, zorder=3)
        med = statistics.median(t)
        ax.plot([med, med], [row - 0.3, row + 0.3], color=INK, lw=2.5)
        ax.text(med, row - 0.38, f"медиана {med:.0f} с", ha="center", fontsize=10.5)
    ax.axvline(60, color=INK, ls="--", lw=1.2)
    ax.text(60.8, 2.4, "N1: 60 с", fontsize=11)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([m[1] for m in MODELS]); ax.invert_yaxis()
    ax.set_xlabel("Время резюме документа, с (точка — документ, черта — медиана)")
    ax.grid(axis="x", color="#d9d9d9", lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(2.6, -0.6)
    save(fig, "fig09_model_latency.png")


def fig_prompt_versions():
    a, b = load("eval_claude-haiku_p2.0.json"), load("eval_claude-haiku.json")
    if not (a and b):
        return
    r = lambda x: 100 * x[0] / x[1]                                                 # noqa: E731
    labels = ["Тип документа определён", "Приняты с 1-й попытки", "Вопросы: ответ и страница",
              "Вопросы без ответа"]
    get = lambda e: [r(e["aggregate"]["doc_type_accuracy"]), 100 - r(e["aggregate"]["first_attempt_rejected_docs"]),  # noqa: E731
                     r(e["aggregate"]["qa_answerable_correct"]), r(e["aggregate"]["qa_unanswerable_correct"])]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    hbars(ax, labels, [("Промпт p2.0", get(a), LIGHT, None), ("Промпт p2.1", get(b), INK, None)], "Доля, %", xmax=112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    save(fig, "fig06_prompt_versions.png")


def fig_tests():
    data = load("test_summary.json")
    mut = load("mutation_results.json")
    if not data:
        return
    order = [("unit", "Unit"), ("integration", "Интеграционные"), ("api", "API"), ("security", "Безопасность"),
             ("ai", "AI-specific"), ("regression", "Регрессия СРМ 1")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    vals = [data["by_marker"].get(k, 0) for k, _ in order]
    ax.barh(range(len(order)), vals, color=INK, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, str(v), va="center", fontsize=11)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([n for _, n in order]); ax.invert_yaxis()
    ax.set_xlabel("Количество тестов (все пройдены)")
    if mut:
        ax.set_title(f"Всего {data['passed']} тестов; мутационная проверка: убито {mut['killed']} из {mut['mutants']} мутантов",
                     fontsize=13)
    ax.grid(axis="x", color="#d9d9d9", lw=0.6); ax.set_axisbelow(True)
    save(fig, "fig07_tests.png")


def fig_perf():
    loc = load("perf_local.json")
    if loc:
        docs = list(loc["stages"])
        stages = [("extract", "Извлечение текста", INK, None), ("prepare", "Подготовка (ПДн, инструкции, поиск)", GRAY, None),
                  ("llm", "Вызов клиента (заглушка)", LIGHT, "////"), ("validate_and_merge", "Валидатор и сборка", LIGHT, None)]
        fig, ax = plt.subplots(figsize=(12, 4.8))
        left = [0.0] * len(docs)
        for key, name, c, h in stages:
            v = [loc["stages"][d][key]["median_ms"] for d in docs]
            ax.barh(range(len(docs)), v, left=left, color=c, edgecolor=INK, hatch=h, height=0.6, label=name)
            left = [a + b for a, b in zip(left, v)]
        for i, (t, d) in enumerate(zip(left, docs)):                  # подпись — медиана полного времени
            ax.text(t + 0.8, i, f"всего {loc['stages'][d]['total']['median_ms']:.1f} мс", va="center", fontsize=11)
        ax.set_yticks(range(len(docs))); ax.set_yticklabels(docs); ax.invert_yaxis()
        ax.set_xlabel("Медиана времени стадий собственного кода конвейера, мс (30 повторов)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=11)
        ax.set_xlim(0, max(left) * 1.25)
        save(fig, "fig10_local_stages.png")
    rt = load("perf_retrieval.json")
    if rt:
        rows = rt["rows"]
        qs = sorted({r["q"] for r in rows}, key=lambda q: [r["q"] for r in rows].index(q))
        short = ["Гарантийный срок", "Цена договора", "Гарантийное удержание"]
        get = lambda mode, key: [next(r[key] for r in rows if r["q"] == q and r["mode"].startswith(mode)) for q in qs]  # noqa: E731
        fig, ax = plt.subplots(figsize=(11, 4.2))
        hbars(ax, short, [("Весь документ (24 стр.)", [x / 1000 for x in get("qa_full", "input_tokens")], LIGHT, None),
                          ("BM25: 4 фрагмента", [x / 1000 for x in get("qa_retrieval", "input_tokens")], INK, None)],
              "Входные токены, тыс.", fmt="{:.1f}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
        save(fig, "fig11_retrieval_tokens.png")


def main():
    fig_mlops(); fig_architecture(); fig_trust(); fig_risk_matrix(); fig_hitl()
    fig_prompt_versions(); fig_tests(); fig_models(); fig_perf()


if __name__ == "__main__":
    main()
