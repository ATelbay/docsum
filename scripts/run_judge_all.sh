#!/bin/sh
# LLM-as-a-judge: каждую модель проверяет модель другого семейства.
cd "$(dirname "$0")/.." || exit 1
.venv/bin/python evaluation/judge.py --tag claude-haiku --judge gpt > results/judge_claude-haiku.log 2>&1; echo "judge haiku done"
.venv/bin/python evaluation/judge.py --tag claude-opus --judge gpt > results/judge_claude-opus.log 2>&1; echo "judge opus done"
.venv/bin/python evaluation/judge.py --tag gpt --judge claude-opus > results/judge_gpt.log 2>&1; echo "judge gpt done"
