#!/bin/bash
# Judge with one open-weight model in its own Slurm job, with as many GPUs as
# its tasks file asks for (vllm_parameters.tensor_parallel_size).
#
# Usage (from the repository root, on the login node):
#   bash scripts/slurm/judge.sh <tasks_file> [main.py options]
#
# Pilot (part of the data; dev partition, 30 min; results in outputs/pilot/):
#   bash scripts/slurm/judge.sh tasks_files/tasks_Qwen3.8-27B.json --pilot \
#       --comparisons en:en_error,en:de,en_error:de \
#       --prompt_keys directly_answer_question_without_cot,directly_answer_with_language_note
#
# Full run of one judge (gpu_h100, 2 h; results in outputs/results/):
#   bash scripts/slurm/judge.sh tasks_files/tasks_Qwen3.8-27B.json
#
# A full run continues where the last one stopped, so if a job runs out of
# time, start the same command again. Change the defaults with environment
# variables: GPUS, PARTITION, TIME, CPUS, MEM, e.g.
#   TIME=04:00:00 bash scripts/slurm/judge.sh tasks_files/tasks_Qwen3.8-27B.json
#
# Logs: outputs/slurm/job-judge/<job id>.out and .err (bash scripts/slurm/status.sh).

set -euo pipefail

if [ -z "${SLURM_JOB_ID:-}" ]; then
    # On the login node: check the setup, then submit this script as a job.
    TASKS_FILE="${1:?Usage: bash scripts/slurm/judge.sh <tasks_file> [main.py options]}"
    for needed in "$TASKS_FILE" config.yml .venv/bin/activate; do
        if [ ! -e "$needed" ]; then
            echo "Not found: $needed (run this from the repository root; see RUNNING.md)" >&2
            exit 1
        fi
    done

    JUDGE_INFO="$(.venv/bin/python -c '
import json, sys
tasks = json.load(open(sys.argv[1]))
print(tasks["judge_model_name"], tasks.get("vllm_parameters", {}).get("tensor_parallel_size", 1))
' "$TASKS_FILE")"
    read -r MODEL TENSOR_PARALLEL <<< "$JUDGE_INFO"
    case "$MODEL" in
        claude*|gemini*)
            echo "$MODEL runs through its batch API, not on the cluster: see scripts/bash/claude-send.sh" >&2
            exit 1
            ;;
    esac

    MODELS_WS="$(ws_find models 2>/dev/null || true)"
    MODEL_DIR="$MODELS_WS/huggingface/hub/models--${MODEL//\//--}"
    if [ -z "$MODELS_WS" ] || [ ! -d "$MODEL_DIR" ]; then
        echo "Warning: $MODEL is not downloaded yet, so the job downloads it (see RUNNING.md)." >&2
    fi

    case " $* " in
        *" --pilot "*) DEFAULT_PARTITION="dev_gpu_h100"; DEFAULT_TIME="00:30:00" ;;
        *) DEFAULT_PARTITION="gpu_h100"; DEFAULT_TIME="02:00:00" ;;
    esac
    GPUS="${GPUS:-$TENSOR_PARALLEL}"
    mkdir -p outputs/slurm/job-judge
    sbatch \
        --job-name="judge-$(basename "$MODEL")" \
        --partition="${PARTITION:-$DEFAULT_PARTITION}" \
        --time="${TIME:-$DEFAULT_TIME}" \
        --nodes=1 \
        --ntasks=1 \
        --gres="gpu:$GPUS" \
        --cpus-per-task="${CPUS:-$((8 * GPUS))}" \
        --mem="${MEM:-$((64 * GPUS))G}" \
        --output=outputs/slurm/job-judge/%j.out \
        --error=outputs/slurm/job-judge/%j.err \
        "$0" "$@"
    exit 0
fi

# In the job.
cd "${SLURM_SUBMIT_DIR:-.}"
TASKS_FILE="$1"
shift

# Model weights are cached in the workspace "models" (see RUNNING.md).
MODELS_WS="$(ws_find models 2>/dev/null || true)"
if [ -z "$MODELS_WS" ]; then
    echo "Workspace 'models' not found. Create it with: ws_allocate models 60" >&2
    exit 1
fi
export HF_HOME="$MODELS_WS/huggingface"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

echo "Job $SLURM_JOB_ID on $(hostname): $TASKS_FILE $*"
echo "Time is $(date +"%H:%M %d-%m-%y"), end time $(date -d "@${SLURM_JOB_END_TIME}" '+%H:%M %d-%m-%y')"

module load devel/cuda/12.8
# Python environment made with "uv sync --extra vllm" (see RUNNING.md).
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u src/main.py --tasks_file "$TASKS_FILE" "$@"
