#!/bin/bash
# Show the status of my Slurm jobs and the end of the newest job's logs.
#
# Usage (from the repository root):
#   bash scripts/slurm/status.sh            # newest job (in the queue, else newest log)
#   bash scripts/slurm/status.sh 9455787    # a specific job
#   watch -n 30 bash scripts/slurm/status.sh   # refresh every 30 s (Ctrl+C to stop)

set -u

echo "=== My jobs in the queue (PD = waiting, R = running) ==="
squeue --me --format="%.10i %.18j %.3t %.10M %.10L %R"
echo

# The job to look at: the given ID, else my newest job still in the queue,
# else the one with the newest log file (a finished job).
JOB_ID="${1:-}"
if [ -z "$JOB_ID" ]; then
    JOB_ID="$(squeue --me --noheader --format=%i | sort -n | tail -n 1)"
fi
if [ -z "$JOB_ID" ]; then
    NEWEST_LOG="$(ls -t outputs/slurm/job-*/*.out 2>/dev/null | head -n 1)"
    if [ -z "$NEWEST_LOG" ]; then
        echo "No job logs in outputs/slurm/ yet (job still waiting, or not started from the repository root)."
        exit 0
    fi
    JOB_ID="$(basename "$NEWEST_LOG" .out)"
fi
LOG_DIR="$(dirname "$(ls outputs/slurm/job-*/"$JOB_ID".out 2>/dev/null | head -n 1)")"

echo "=== Job $JOB_ID ==="
sacct -j "$JOB_ID" -X --format=JobID,JobName%18,State,Elapsed,Timelimit,ExitCode
echo

if [ -f "$LOG_DIR/$JOB_ID.out" ]; then
    echo "--- last lines of $LOG_DIR/$JOB_ID.out ---"
    tail -n 8 "$LOG_DIR/$JOB_ID.out"
    echo
    echo "--- last lines of $LOG_DIR/$JOB_ID.err (progress bars, errors) ---"
    # Progress bars overwrite their line with \r; show only the latest state of each.
    tr '\r' '\n' < "$LOG_DIR/$JOB_ID.err" | grep -v '^\s*$' | tail -n 5 | cut -c 1-160
    if grep -qE "Traceback|Error" "$LOG_DIR/$JOB_ID.err" "$LOG_DIR/$JOB_ID.out" 2>/dev/null; then
        echo
        echo "Note: the logs contain 'Traceback' or 'Error'. Lines marked WARNING are usually harmless;"
        echo "look at the end of the .err file:  less +G $LOG_DIR/$JOB_ID.err"
    fi
else
    echo "No log file for job $JOB_ID yet (it has not started)."
fi
