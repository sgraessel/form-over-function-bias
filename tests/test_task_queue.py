"""Tests for the task queue and the comparison generator."""

import json

import pytest

from utils.tasks.comparisons import build_comparisons, update_comparisons
from utils.tasks.task_queue import (
    COMPLETED,
    SUBMITTED,
    get_next_open_comparison,
    is_all_comparisons_finished,
    is_all_meta_tasks_finished,
    mark_meta_task_as_finished,
    set_comparison_status,
)

EXPERIMENT = {
    "source_variant": "en",
    "error_suffix": "_error",
    "languages": {"de": "German", "es": "Spanish"},
    "dialects": {},
}


def test_build_comparisons_default():
    assert build_comparisons(EXPERIMENT) == [
        ("en", "en_error"),
        ("en", "de"),
        ("en", "es"),
        ("en_error", "de"),
        ("en_error", "es"),
    ]


def test_build_comparisons_options():
    pairs = build_comparisons(
        {**EXPERIMENT, "error_translations": True, "all_pairs": True}
    )
    assert (
        ("de", "de_error") in pairs
        and ("de_error", "en") in pairs
        and ("de", "es") in pairs
    )
    assert len(pairs) == len(set(pairs))


def test_update_comparisons_keeps_status():
    tasks = {
        "comparisons": [
            {"a": "en", "b": "en_error", "status": COMPLETED},
            {"a": "en", "b": "old", "status": COMPLETED},
        ]
    }
    update_comparisons(tasks, [("en", "en_error"), ("en", "de")])
    assert tasks["comparisons"] == [
        {"a": "en", "b": "en_error", "status": COMPLETED},
        {"a": "en", "b": "de", "status": "NOT_FINISHED"},
    ]


def test_comparison_lifecycle(tmp_path):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(update_comparisons({}, [("en", "de"), ("en", "es")])))

    tasks = set_comparison_status(str(path), "en", "de", SUBMITTED)
    assert get_next_open_comparison(tasks) == {
        "a": "en",
        "b": "es",
        "status": "NOT_FINISHED",
    }
    tasks = set_comparison_status(str(path), "en", "es", COMPLETED)
    assert get_next_open_comparison(tasks) is None
    assert not is_all_comparisons_finished(tasks)  # en vs de is only submitted
    tasks = set_comparison_status(str(path), "en", "de", COMPLETED)
    assert is_all_comparisons_finished(tasks)
    with pytest.raises(KeyError):
        set_comparison_status(str(path), "en", "fr", COMPLETED)


def test_meta_tasks_ignore_comments(tmp_path):
    path = tmp_path / "meta.json"
    path.write_text(
        json.dumps(
            {"_comment": ["x"], "1": {"path": "a.json", "status": "NOT_FINISHED"}}
        )
    )
    assert not is_all_meta_tasks_finished(str(path))
    mark_meta_task_as_finished(str(path), "a.json")
    assert is_all_meta_tasks_finished(str(path))
