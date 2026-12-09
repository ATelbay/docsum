#!/bin/sh
# Оценка всех моделей на тестовом наборе (последовательно, чтобы не упираться в лимиты подписок).
cd "$(dirname "$0")/.." || exit 1
for m in claude-haiku claude-opus gpt; do
  .venv/bin/python evaluation/evaluate.py --llm "$m" --workers 4 > "results/eval_${m}.log" 2>&1
  echo "done $m $(date +%H:%M:%S)"
done
