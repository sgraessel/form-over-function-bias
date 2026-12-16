#!/bin/bash
#SBATCH --partition="dev_gpu_h100"
#SBATCH --job-name="translategemma"
#SBATCH --output=outputs/slurm/job-%x/%j.out
#SBATCH --error=outputs/slurm/job-%x/%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=ALL

# Translate answer variants with TranslateGemma (vLLM, one GPU).
#
# Usage (from the repository root):
#   sbatch --partition=gpu_h100 --time=01:00:00 scripts/slurm/translate-gemma.sh de fr hr ko sv
#                                                                       # all answers -> data/answers/gpt-4.1/
#   sbatch scripts/slurm/translate-gemma.sh preview de fr hr ko sv         # 3 answers each -> outputs/rewrites/previews/
#   MODEL=google/translategemma-12b-it sbatch scripts/slurm/translate-gemma.sh de
#   EXTRA="--overwrite" sbatch scripts/slurm/translate-gemma.sh de      # replace existing files
#
# The default partition (dev_gpu_h100) is for tests like the preview; full runs
# go to gpu_h100 (the command-line options override the #SBATCH lines).
#
# The variants must be languages in experiment.json. config.yml needs
# huggingface_hub_token (Gemma license accepted on Hugging Face).

set -e # exit on error
set -u # treat unset variables as an error

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
# Model weights are cached in the workspace "models" (create it once with:
# ws_allocate models 60), so they are downloaded only once. See RUNNING.md.
MODELS_WS="$(ws_find models 2>/dev/null || true)"
if [ -z "$MODELS_WS" ]; then
    echo "Workspace 'models' not found. Create it with: ws_allocate models 60" >&2
    exit 1
fi
export HF_HOME="$MODELS_WS/huggingface"
MODEL="${MODEL:-google/translategemma-27b-it}"
EXTRA="${EXTRA:-}"

ACTION="run"
if [ "${1:-}" = "preview" ]; then
    ACTION="preview"
    shift
fi
if [ "$#" -eq 0 ]; then
    echo "No variants given, e.g.: sbatch scripts/slurm/translate-gemma.sh de fr hr ko sv" >&2
    exit 1
fi

echo "Time is $(date +"%H:%M %d-%m-%y") ($(date +%s))"
echo "$ACTION $* with $MODEL"

module load devel/cuda/12.8
# Python environment made with "uv sync --extra vllm" (see RUNNING.md).
source .venv/bin/activate

python -u src/rewrite.py "$ACTION" "$@" --model "$MODEL" $EXTRA

echo "Done at $(date +"%H:%M %d-%m-%y")"
