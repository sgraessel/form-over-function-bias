#!/bin/bash
# Print the metrics of one judgements file, optionally with the error effect against a baseline.
# Usage (from the repository root):
#   bash scripts/bash/analyze_results.sh <judgements.json> [<baseline.json>]
#   e.g. bash scripts/bash/analyze_results.sh outputs/judgements/gpt-4.1/phi-4/en_error_vs_de.json \
#                                             outputs/judgements/gpt-4.1/phi-4/en_vs_de.json
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <judgements.json> [<baseline.json>]" >&2
    exit 1
fi

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
if [ "$#" -ge 2 ]; then
    python -u src/evaluation/analyze_results.py "$1" --baseline "$2"
else
    python -u src/evaluation/analyze_results.py "$1"
fi
