#!/bin/bash
set -euo pipefail


export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -u src/evaluation/rewriting_analysis.py