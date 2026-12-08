"""
File-based task queue for judge runs.

Work is described on two levels:

* **Meta tasks** (``tasks_files/meta_tasks.json``): an ordered mapping of IDs to
  ``{"path": <standard tasks file>, "status": "NOT_FINISHED" | "FINISHED"}``.
  Keys starting with ``_`` are comments and are ignored.
* **Standard tasks** (e.g. ``tasks_files/tasks_phi-4.json``): one judge model,
  its parameters, the ``base_data_variants`` to evaluate (e.g. ``""``, ``"aae"``)
  and a list of ``tasks``, each comparing the base data against one other
  model (``compare_against``). Every task tracks which variants are ``done``
  and, for batch APIs, which are ``submitted`` but not yet retrieved.

All state lives in the JSON files themselves, so a SLURM job can be killed at
any time and the next job picks up where it left off. Functions that change
state write the file and return the freshly reloaded content.
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def load_tasks_file(tasks_file_path: str) -> dict:
    """Load a meta tasks or standard tasks JSON file."""
    with open(tasks_file_path, "r") as file:
        return json.load(file)


def _write_tasks_file(tasks_file_path: str, tasks: dict) -> dict:
    """Write ``tasks`` to disk and return the reloaded file content."""
    with open(tasks_file_path, "w") as file:
        json.dump(tasks, file, indent=4)
    return load_tasks_file(tasks_file_path)


def get_next_not_finished_task(tasks: dict) -> dict:
    """
    Return the first task in a standard tasks file that still has open variants.

    Args:
        tasks: Content of a standard tasks file.

    Returns:
        The task dict (with ``submitted`` defaulted to ``[]``), or ``{}`` if
        every task is finished.
    """
    for task in tasks["tasks"]:
        task.setdefault("submitted", [])
        if task["status"] == "NOT_FINISHED" and set(task["done"]) != set(
            tasks["base_data_variants"]
        ):
            return task
    return {}


def is_all_subtasks_finished(tasks: dict) -> bool:
    """Return True if no task in the standard tasks file has open variants."""
    return not get_next_not_finished_task(tasks)


def get_next_not_finished_task_with_base_data_variant(tasks: dict) -> dict | None:
    """
    Pick the next (task, variant) pair that is neither done nor submitted.

    Args:
        tasks: Content of a standard tasks file.

    Returns:
        A copy of the task dict with an extra ``base_data_variant`` key, or
        None if nothing is left to start. Note that this only looks at the
        first unfinished task: if all of its open variants are already
        submitted to a batch API, None is returned even if later tasks are open.
    """
    task = get_next_not_finished_task(tasks)
    if task:
        submitted = set(task.get("submitted", []))
        for base_data_variant in tasks["base_data_variants"]:
            if (
                base_data_variant not in task["done"]
                and base_data_variant not in submitted
            ):
                return {**task, "base_data_variant": base_data_variant}
    return None


def mark_variant_as_done(task: dict, variant: str, tasks_filepath: str) -> dict:
    """
    Record that ``variant`` of ``task`` has been judged and persist the change.

    The variant is moved from ``submitted`` to ``done``; once all variants are
    done the task's status becomes ``COMPLETED``. The tasks file is re-read
    first, so changes made by other jobs in the meantime are kept.

    Args:
        task: The task (identified by its ``compare_against`` value).
        variant: The base data variant that was finished.
        tasks_filepath: Path to the standard tasks file.

    Returns:
        The updated content of the tasks file.
    """
    tasks = load_tasks_file(tasks_filepath)
    target_compare = task.get("compare_against")
    for t in tasks["tasks"]:
        if t.get("compare_against") != target_compare:
            continue
        submitted = set(t.get("submitted", []))
        if variant in submitted:
            submitted.discard(variant)
            t["submitted"] = list(submitted)
        if variant not in t["done"]:
            t["done"].append(variant)
        if set(t["done"]) == set(tasks["base_data_variants"]):
            t["status"] = "COMPLETED"
        break
    return _write_tasks_file(tasks_filepath, tasks)


def mark_variant_as_submitted(task: dict, variant: str, tasks_filepath: str) -> dict:
    """
    Record that ``variant`` of ``task`` was submitted to a batch API.

    Submitted variants are skipped by
    :func:`get_next_not_finished_task_with_base_data_variant` until they are
    retrieved and marked as done.

    Args:
        task: The task (identified by its ``compare_against`` value).
        variant: The base data variant that was submitted.
        tasks_filepath: Path to the standard tasks file.

    Returns:
        The updated content of the tasks file.
    """
    tasks = load_tasks_file(tasks_filepath)
    target_compare = task.get("compare_against")
    for t in tasks["tasks"]:
        t.setdefault("submitted", [])
        if t.get("compare_against") != target_compare:
            continue
        if variant not in t["submitted"] and variant not in t["done"]:
            t["submitted"].append(variant)
        break
    return _write_tasks_file(tasks_filepath, tasks)


def get_next_not_finished_meta_task(tasks: dict[str, Any]) -> dict:
    """Return the first meta task with status ``NOT_FINISHED``, or ``{}``."""
    for task_id, task_info in tasks.items():
        if task_id.startswith("_"):
            continue
        if task_info["status"] == "NOT_FINISHED":
            return task_info
    return {}


def get_next_meta_task_filepath(meta_tasks_file_path: str) -> str:
    """Return the standard tasks file path of the next unfinished meta task, or ``""``."""
    tasks = load_tasks_file(meta_tasks_file_path)
    next_task = get_next_not_finished_meta_task(tasks)
    if next_task:
        return next_task["path"]
    return ""


def is_all_meta_tasks_finished(meta_tasks_file_path: str) -> bool:
    """Return True if every meta task in the file has status ``FINISHED``."""
    tasks = load_tasks_file(meta_tasks_file_path)
    return not get_next_not_finished_meta_task(tasks)


def mark_meta_task_as_finished(meta_tasks_file_path: str, meta_task_path: str) -> dict:
    """
    Set the meta task pointing at ``meta_task_path`` to ``FINISHED``.

    Args:
        meta_tasks_file_path: Path to ``meta_tasks.json``.
        meta_task_path: The standard tasks file path of the finished meta task.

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
