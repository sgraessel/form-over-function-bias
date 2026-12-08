"""Tests for the file-based task queue."""

import json

from utils.tasks.task_queue import (
    get_next_not_finished_task_with_base_data_variant,
    is_all_meta_tasks_finished,
    load_tasks_file,
    mark_meta_task_as_finished,
    mark_variant_as_done,
    mark_variant_as_submitted,
)


def write(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def test_variant_lifecycle(tmp_path):
    tasks_path = write(
        tmp_path / "tasks.json",
        {
            "base_data_variants": ["", "aae"],
            "tasks": [{"compare_against": "m", "status": "NOT_FINISHED", "done": []}],
        },
    )
    tasks = load_tasks_file(tasks_path)

    task = get_next_not_finished_task_with_base_data_variant(tasks)
    assert task["base_data_variant"] == ""
    tasks = mark_variant_as_submitted(task, "", tasks_path)

    task = get_next_not_finished_task_with_base_data_variant(tasks)
    assert task["base_data_variant"] == "aae"
    tasks = mark_variant_as_done(task, "aae", tasks_path)
    assert (
        get_next_not_finished_task_with_base_data_variant(tasks) is None
    )  # "" is still submitted

    tasks = mark_variant_as_done(task, "", tasks_path)
    assert tasks["tasks"][0]["status"] == "COMPLETED"
    assert tasks["tasks"][0]["submitted"] == []


def test_meta_tasks_ignore_comments(tmp_path):
    meta_path = write(
        tmp_path / "meta.json",
        {
            "_comment": ["comments are skipped"],
            "1": {"path": "a.json", "status": "NOT_FINISHED"},
        },
    )
    assert not is_all_meta_tasks_finished(meta_path)
    mark_meta_task_as_finished(meta_path, "a.json")
    assert is_all_meta_tasks_finished(meta_path)
