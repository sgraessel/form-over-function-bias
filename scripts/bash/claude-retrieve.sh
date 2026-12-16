#!/bin/bash
set -euo pipefail
# Usage: bash scripts/bash/claude-retrieve.sh
# Collects every finished batch in outputs/batch_queue (full runs and pilots);
# batches that are still running stay queued, so run it again later.

echo "Time is $(date +"%H:%M %d-%m-%y") ($(date +%s))"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export ANTHROPIC_MODE=retrieve
uv run python src/main.py --tasks_file "${1:-tasks_files/tasks_claude-sonnet-5-5.json}" "${@:2}"
