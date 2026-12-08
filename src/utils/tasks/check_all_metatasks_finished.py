"""
Check whether all judge tasks are done; used by the SLURM resubmission loop.

``scripts/slurm/start-generate-judgements.sh`` runs this after each job:

1. Load the tasks file of the next unfinished meta task in
   ``meta_tasks.json``.
2. If all of its comparisons are COMPLETED, mark that meta task as ``FINISHED``.
3. Exit with code 0 if every meta task is finished, otherwise 1, which makes
   the SLURM script submit another job.

Usage:
    python src/utils/tasks/check_all_metatasks_finished.py [--meta_tasks_file PATH]
"""

import sys

from utils.tasks.task_queue import (
    get_next_meta_task_filepath,
    is_all_meta_tasks_finished,
    is_all_comparisons_finished,
    load_tasks_file,
    mark_meta_task_as_finished,
)
from utils.utils import parse_args

if __name__ == "__main__":
    args = parse_args()
    meta_tasks_filepath = args.meta_tasks_file

    next_meta_task_filepath = get_next_meta_task_filepath(meta_tasks_filepath)
    if next_meta_task_filepath:
        standard_tasks = load_tasks_file(next_meta_task_filepath)
        if is_all_comparisons_finished(standard_tasks):
            mark_meta_task_as_finished(meta_tasks_filepath, next_meta_task_filepath)

    sys.exit(0 if is_all_meta_tasks_finished(meta_tasks_filepath) else 1)
