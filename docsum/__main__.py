"""CLI:  python -m docsum <файл> [--llm mock|claude-opus|claude-haiku|gpt|anthropic-api]
                            [--question "..."] [--mock-mode ...] [--out result.json] [--log logs/cli.jsonl]

Код возврата: 0 — ответ принят валидатором; 1 — нужна ручная проверка, файл отклонён или модель недоступна.
"""
import argparse
import sys

from . import config, pipeline
from .llm_client import MockLLM, make_client
from .telemetry import RequestLog


def main(argv=None):
    cfg = config.load()
    ap = argparse.ArgumentParser(prog="docsum")
    ap.add_argument("file")
    ap.add_argument("--llm", choices=list(cfg["llm"]["models"]), default=cfg["llm"]["default"])
    ap.add_argument("--mock-mode", default="ok",
                    help="ok|hallucinate|bad_json|bad_page|bad_quote|wrong_page|down|inject")
    ap.add_argument("--question")
    ap.add_argument("--qa-mode", choices=["full", "retrieval"])
    ap.add_argument("--summary-mode", choices=["single", "map_reduce"])
    ap.add_argument("--out")
    ap.add_argument("--log", help="файл журнала JSONL")
    a = ap.parse_args(argv)
    client = MockLLM(a.mock_mode) if a.llm == "mock" else make_client(a.llm, cfg)
    out = pipeline.run(a.file, client, task="qa" if a.question else "summary", question=a.question, cfg=cfg,
                       log=RequestLog(a.log) if a.log else None, user="cli",
                       qa_mode=a.qa_mode, summary_mode=a.summary_mode)
    text = out.to_json()
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)
    print(text)
    return 0 if out.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
