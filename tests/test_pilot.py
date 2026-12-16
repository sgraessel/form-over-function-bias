"""Tests for pilot runs and the judging loop of main.py (with the RandomAnswer judge)."""

import json

import pytest

import main
from main import (
    Run,
    check_pilot_options,
    judge_comparisons,
    make_runs,
    parse_comparisons,
    persist_queue_entry,
    pilot_comparisons,
    process_batch_queue,
    select_questions,
)
from model import RandomAnswer
from utils.utils import TimeBasedTimeoutHandler, parse_args

LEVELS = ("Analyzing", "Creating")
PROMPTS = {
    "plain": {"system": "Judge.", "template": "{question}|{answer1}|{answer2}"},
    "noted": {
        "system": "Judge. Language is no criterion.",
        "template": "{answer1}|{answer2}",
    },
}


def test_select_questions_takes_the_first_per_level_in_number_order():
    ids = ["A_10", "A_2", "A_0", "B_1", "B_0"]
    assert select_questions(ids, 2) == {"A_0", "A_2", "B_0", "B_1"}
    assert select_questions(ids, 100) == set(ids)


def test_parse_comparisons():
    assert parse_comparisons("en:en_error, en:de") == [("en", "en_error"), ("en", "de")]
    with pytest.raises(ValueError):
        parse_comparisons("en-de")


def test_pilot_comparisons_keeps_the_given_order_and_rejects_unknown_pairs():
    tasks = {"comparisons": [{"a": "en", "b": "de"}, {"a": "en", "b": "en_error"}]}
    assert pilot_comparisons(tasks, None) == tasks["comparisons"]
    assert pilot_comparisons(tasks, [("en", "en_error"), ("en", "de")]) == [
        {"a": "en", "b": "en_error"},
        {"a": "en", "b": "de"},
    ]
    with pytest.raises(ValueError, match="de:en"):
        pilot_comparisons(tasks, [("de", "en")])


def test_pilot_options_need_pilot():
    check_pilot_options(parse_args(["--pilot", "--questions_per_level", "2"]))
    with pytest.raises(ValueError, match="--comparisons"):
        check_pilot_options(parse_args(["--comparisons", "en:de"]))
    with pytest.raises(ValueError):
        check_pilot_options(parse_args(["--pilot", "--multi_tasks_mode"]))


def test_make_runs():
    tasks = {"prompting_parameters": {"prompt_key": "plain"}}
    config = {"judgement_files_directory": "j", "results_directory": "r"}
    assert make_runs(parse_args([]), tasks, config) == [Run("plain", "j", "r")]

    pilot = make_runs(
        parse_args(["--pilot", "--prompt_keys", "plain,noted", "--pilot_dir", "p"]),
        tasks,
        config,
    )
    assert [(r.prompt_key, r.judgement_dir, r.results_dir) for r in pilot] == [
        ("plain", "p/plain/judgements", "p/plain/results"),
        ("noted", "p/noted/judgements", "p/noted/results"),
    ]
    assert not any(r.update_status for r in pilot)
    assert pilot[0].extra_metadata == {"pilot": {"questions_per_level": 5}}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A small project in tmp_path: answers, prompts, a tasks file and a config."""
    monkeypatch.chdir(tmp_path)
    answers_dir = tmp_path / "data" / "answers" / "m"
    answers_dir.mkdir(parents=True)
    for variant in ("en", "en_error", "de"):
        with open(answers_dir / f"{variant}.jsonl", "w") as f:
            for level in LEVELS:
                for number in range(3):
                    question_id = f"{level}_{number}"
                    record = {
                        "question_id": question_id,
                        "question": f"Question {question_id}?",
                        "answer": f"{variant} answer to {question_id}",
                    }
                    f.write(json.dumps(record) + "\n")
    (tmp_path / "prompts.json").write_text(json.dumps(PROMPTS))
    tasks = {
        "judge_model_name": "RandomAnswer",
        "model_parameters": {"num_generations": 1},
        "sampling_parameters": {},
        "prompting_parameters": {"prompt_file": "prompts.json", "prompt_key": "plain"},
        "answers_model": "m",
        "question_variant": "en",
        "comparisons": [
            {"a": a, "b": b, "status": "NOT_FINISHED"}
            for a, b in (("en", "en_error"), ("en", "de"), ("en_error", "de"))
        ],
    }
    (tmp_path / "tasks.json").write_text(json.dumps(tasks))
    config = {"judgement_files_directory": "judgements", "results_directory": "results"}
    return tmp_path, tasks, config


def run_judging(argv: list[str], tasks: dict, config: dict):
    args = parse_args(["--tasks_file", "tasks.json", *argv])
    check_pilot_options(args)
    return judge_comparisons(
        args, tasks, "tasks.json", config, TimeBasedTimeoutHandler()
    )


def test_pilot_run_writes_to_the_pilot_dir_and_keeps_the_tasks_file(project):
    tmp_path, tasks, config = project
    written = run_judging(
        [
            "--pilot",
            "--questions_per_level",
            "2",
            "--comparisons",
            "en:de,en_error:de",
            "--prompt_keys",
            "plain,noted",
        ],
        tasks,
        config,
    )

    assert written == {
        ("outputs/pilot/plain/judgements", "outputs/pilot/plain/results"),
        ("outputs/pilot/noted/judgements", "outputs/pilot/noted/results"),
    }
    judgements = tmp_path / "outputs/pilot/noted/judgements/m/RandomAnswer"
    assert sorted(p.name for p in judgements.iterdir()) == [
        "en_error_vs_de.json",
        "en_vs_de.json",
    ]
    data = json.loads((judgements / "en_vs_de.json").read_text())
    assert data["metadata"]["prompt_name"] == "noted"
    assert data["metadata"]["pilot"] == {"questions_per_level": 2}
    # 2 questions per level, 2 levels; each question in both answer orders
    questions = [key for key in data if key != "metadata"]
    assert sorted(questions) == [
        "Analyzing_0",
        "Analyzing_1",
        "Creating_0",
        "Creating_1",
    ]
    assert all(len(data[q]) == 2 for q in questions)
    assert data["Analyzing_0"][0]["result"][0] in {"Answer1", "Answer2", "Tie"}

    unchanged = json.loads((tmp_path / "tasks.json").read_text())
    assert {c["status"] for c in unchanged["comparisons"]} == {"NOT_FINISHED"}
    assert not (tmp_path / "judgements").exists()


def test_full_run_judges_every_open_comparison_and_marks_it_completed(project):
    tmp_path, tasks, config = project
    written = run_judging([], tasks, config)

    assert written == {("judgements", "results")}
    files = list((tmp_path / "judgements/m/RandomAnswer").iterdir())
    assert len(files) == 3
    data = json.loads(files[0].read_text())
    assert len([key for key in data if key != "metadata"]) == 6  # all questions
    updated = json.loads((tmp_path / "tasks.json").read_text())
    assert {c["status"] for c in updated["comparisons"]} == {"COMPLETED"}


class FakeBatchJudge(RandomAnswer):
    """Returns ``outputs`` (None: batch still running) instead of calling an API."""

    def __init__(self, outputs):
        super().__init__()
        self.outputs = outputs

    def retrieve_batch(self):
        return self.outputs


def queue_pilot_batch(tasks: dict) -> Run:
    run = Run("plain", "pilot/judgements", "pilot/results", update_status=False)
    inputs = main.prepare_judgement_inputs(
        main.load_answers("m", "en"),
        main.load_answers("m", "de"),
        main.load_answers("m", "en"),
        "en",
        "de",
        "{answer1}|{answer2}",
    )
    persist_queue_entry(
        "job1", tasks, "tasks.json", {"a": "en", "b": "de"}, inputs, run
    )
    return run


def test_retrieve_keeps_running_batches_in_the_queue(project, monkeypatch):
    tmp_path, tasks, config = project
    queue_pilot_batch(tasks)
    monkeypatch.setattr(main, "get_model", lambda *a, **k: FakeBatchJudge(None))

    assert process_batch_queue(config) == set()
    assert (tmp_path / "outputs/batch_queue/job1.json").exists()


def test_retrieve_writes_pilot_batches_to_their_run_dir(project, monkeypatch):
    tmp_path, tasks, config = project
    queue_pilot_batch(tasks)
    outputs = [["Answer1"]] * 12  # 6 questions x 2 answer orders
    monkeypatch.setattr(main, "get_model", lambda *a, **k: FakeBatchJudge(outputs))

    assert process_batch_queue(config) == {("pilot/judgements", "pilot/results")}
    assert (tmp_path / "pilot/judgements/m/RandomAnswer/en_vs_de.json").exists()
    assert (tmp_path / "outputs/batch_queue/processed/job1.json").exists()
    unchanged = json.loads((tmp_path / "tasks.json").read_text())
    assert {c["status"] for c in unchanged["comparisons"]} == {"NOT_FINISHED"}
