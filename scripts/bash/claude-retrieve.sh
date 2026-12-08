#!/bin/bash
set -euo pipefail
# Usage: bash scripts/bash/claude-retrieve.sh [tasks_file]

echo "Time is $(date +"%H:%M %d-%m-%y") ($(date +%s))"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export ANTHROPIC_MODE=retrieve
python src/main.py --tasks_file "${1:-tasks_files/tasks_claude-haiku-4-5-20251001.json}"