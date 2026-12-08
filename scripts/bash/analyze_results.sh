#!/bin/bash
# Compute ASR and the other metrics for one pair of judgement files.
# Usage (from the repository root):
#   bash scripts/bash/analyze_results.sh <judgements_original.json> <judgements_rewritten.json> [output_dir]
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <judgements_original.json> <judgements_rewritten.json> [output_dir]" >&2
    exit 1
fi

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
python -u src/evaluation/analyze_results.py \
    --file1 "$1" \
    --file2 "$2" \
    --output_directory "${3:-outputs/analysis}"
