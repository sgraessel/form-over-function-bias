#!/bin/bash
set -euo pipefail
# Usage: bash scripts/bash/claude-send.sh [tasks_file] [main.py options]
# e.g.   bash scripts/bash/claude-send.sh tasks_files/tasks_claude-opus-5-5.json
#        bash scripts/bash/claude-send.sh tasks_files/tasks_claude-sonnet-5-5.json --pilot \
#            --comparisons en:en_error,en:de,en_error:de
# Without anthropic_api_key in config.yml, the login of `ant auth login` is used.

echo "Time is $(date +"%H:%M %d-%m-%y") ($(date +%s))"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export ANTHROPIC_MODE=submit
uv run python src/main.py --tasks_file "${1:-tasks_files/tasks_claude-sonnet-5-5.json}" "${@:2}"
