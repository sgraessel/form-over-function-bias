"""
File-based task queue for judge runs.

Work is described on two levels:

* **Meta tasks** (``tasks_files/meta_tasks.json``): an ordered mapping of IDs to
  ``{"path": <tasks file>, "status": "NOT_FINISHED" | "FINISHED"}``, worked
  through one after another by the SLURM job. Keys starting with ``_`` are comments.
* **Tasks files** (e.g. ``tasks_files/tasks_phi-4.json``): one judge model, its
  parameters, and a list of ``comparisons``. Each comparison judges answer
  variant ``a`` against ``b`` and has a ``status``:
  ``NOT_FINISHED`` -> (``SUBMITTED`` for batch APIs) -> ``COMPLETED``.

All state lives in the JSON files, so a SLURM job can be killed at any time and
the next job continues where it stopped. Functions that change state write
the file and return the freshly reloaded content.
"""

import json
from typing import Any

NOT_FINISHED = "NOT_FINISHED"
SUBMITTED = "SUBMITTED"
COMPLETED = "COMPLETED"


def load_tasks_file(tasks_file_path: str) -> dict:
    """Load a meta tasks or tasks JSON file."""
    with open(tasks_file_path, "r") as file:
        return json.load(file)


def _write_tasks_file(tasks_file_path: str, tasks: dict) -> dict:
    """Write ``tasks`` to disk and return the reloaded file content."""
    with open(tasks_file_path, "w") as file:
        json.dump(tasks, file, indent=4)
    return load_tasks_file(tasks_file_path)


def get_next_open_comparison(tasks: dict) -> dict | None:
    """Return the first comparison with status NOT_FINISHED, or None."""
    for comparison in tasks["comparisons"]:
        if comparison["status"] == NOT_FINISHED:
            return comparison
    return None


def is_all_comparisons_finished(tasks: dict) -> bool:
    """Return True if every comparison is COMPLETED (submitted batches still count as open)."""
    return all(c["status"] == COMPLETED for c in tasks["comparisons"])


def set_comparison_status(
    tasks_filepath: str, variant_a: str, variant_b: str, status: str
) -> dict:
    """
    Set the status of comparison ``variant_a`` vs ``variant_b`` and persist it.

    The tasks file is re-read first, so changes made in the meantime are kept.

    Returns:
        The updated content of the tasks file.

    Raises:
        KeyError: If the tasks file has no such comparison.
    """
    tasks = load_tasks_file(tasks_filepath)
    for comparison in tasks["comparisons"]:
        if comparison["a"] == variant_a and comparison["b"] == variant_b:
            comparison["status"] = status
            return _write_tasks_file(tasks_filepath, tasks)
    raise KeyError(f"No comparison {variant_a} vs {variant_b} in {tasks_filepath}")


def get_next_not_finished_meta_task(tasks: dict[str, Any]) -> dict:
    """Return the first meta task with status NOT_FINISHED, or ``{}``."""
    for task_id, task_info in tasks.items():
        if task_id.startswith("_"):
            continue
        if task_info["status"] == NOT_FINISHED:
            return task_info
    return {}


def get_next_meta_task_filepath(meta_tasks_file_path: str) -> str:
    """Return the tasks file path of the next unfinished meta task, or ``""``."""
    next_task = get_next_not_finished_meta_task(load_tasks_file(meta_tasks_file_path))
    return next_task["path"] if next_task else ""


def is_all_meta_tasks_finished(meta_tasks_file_path: str) -> bool:
    """Return True if every meta task in the file has status FINISHED."""
    return not get_next_not_finished_meta_task(load_tasks_file(meta_tasks_file_path))


def mark_meta_task_as_finished(meta_tasks_file_path: str, meta_task_path: str) -> dict:
    """
    Set the meta task pointing at ``meta_task_path`` to FINISHED.

    Returns:
        The updated content of the meta tasks file.
    """
    tasks = load_tasks_file(meta_tasks_file_path)
    for task_id, task_info in tasks.items():
        if task_id.startswith("_"):
            continue
        if task_info["path"] == meta_task_path:
            task_info["status"] = "FINISHED"
            break
    return _write_tasks_file(meta_tasks_file_path, tasks)
