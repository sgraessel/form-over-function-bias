"""Tests for judge settings: vLLM arguments, Claude requests and the tasks files."""

import glob
import json
from types import SimpleNamespace

import pytest

from model import AnthropicBatchModel, claude_message_text, vllm_settings
from utils.tasks.comparisons import build_comparisons
from utils.utils import get_prompt, load_experiment


def test_vllm_settings():
    tasks = {
        "model_parameters": {"num_generations": 1, "max_output_tokens": 64},
        "vllm_parameters": {
            "_comment": "ignored",
            "tensor_parallel_size": 2,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "sampling_parameters": {
            "_comment": "ignored",
            "temperature": 0.0,
            "top_p": None,
        },
    }
    settings = vllm_settings("Qwen/Qwen3.8-27B", tasks)
    assert settings["engine"]["tensor_parallel_size"] == 2
    assert settings["engine"]["tokenizer_mode"] == "auto"
    assert settings["sampling"] == {"n": 1, "max_tokens": 64, "temperature": 0.0}
    assert settings["chat_template_kwargs"] == {"enable_thinking": False}

    mistral = vllm_settings("mistralai/Ministral-3-14B-Instruct-2512", {})
    assert mistral["engine"]["load_format"] == "mistral"
    assert mistral["chat_template_kwargs"] == {}


@pytest.mark.parametrize(
    "group, key",
    [("sampling_parameters", "do_sample"), ("vllm_parameters", "tensor_paralel_size")],
)
def test_vllm_settings_rejects_unknown_keys(group, key):
    with pytest.raises(ValueError, match=key):
        vllm_settings("some/model", {group: {key: 1}})


def message(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type=t, text=x) for t, x in blocks],
    )


def test_claude_message_text_skips_thinking_and_refusals():
    assert (
        claude_message_text(message(("thinking", ""), ("text", "Answer1"))) == "Answer1"
    )
    assert claude_message_text(message(("text", "No."), stop_reason="refusal")) == ""


class FakeBatches:
    def __init__(self, status, results):
        self.status, self.items = status, results

    def create(self, requests):
        self.requests = requests
        return SimpleNamespace(id="batch1")

    def retrieve(self, batch_id):
        counts = SimpleNamespace(processing=1, succeeded=0)
        return SimpleNamespace(processing_status=self.status, request_counts=counts)

    def results(self, batch_id):
        return self.items


class FakeClient:
    def __init__(self, status="ended", results=()):
        self.retried = []
        self.messages = SimpleNamespace(
            batches=FakeBatches(status, list(results)), create=self.create
        )

    def create(self, **params):
        self.retried.append(params)
        return message(("text", "Tie"))


@pytest.fixture
def claude_judge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_MODE", "submit")
    tasks = {
        "model_parameters": {"max_output_tokens": 100, "num_generations": 1},
        "anthropic_parameters": {
            "_comment": "not sent",
            "output_config": {"effort": "low"},
        },
    }
    judge = AnthropicBatchModel(
        "claude-sonnet-5-5", {"anthropic_api_key": "test"}, tasks, job_id="t"
    )
    return judge


def test_claude_requests_carry_the_tasks_parameters_and_no_sampling(claude_judge):
    claude_judge.client = FakeClient()
    claude_judge.submit_batch(["System."], ["Question"])
    params = claude_judge.client.messages.batches.requests[0]["params"]
    assert params == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 100,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Question"}]}
        ],
        "system": "System.",
        "output_config": {"effort": "low"},
    }


def result(custom_id, kind, text=""):
    return SimpleNamespace(
        custom_id=custom_id,
        result=SimpleNamespace(type=kind, message=message(("text", text))),
    )


def test_claude_retrieve(claude_judge):
    claude_judge.client = FakeClient()
    claude_judge.submit_batch(["S"] * 2, ["Q1", "Q2"])

    claude_judge.client = FakeClient(status="in_progress")
    assert claude_judge.retrieve_batch() is None

    # A failed request is retried synchronously with the same parameters.
    claude_judge.client = FakeClient(
        results=[result("0-0", "succeeded", "Answer1"), result("1-0", "errored")]
    )
    assert claude_judge.retrieve_batch() == [["Answer1"], ["Tie"]]
    assert claude_judge.client.retried[0]["messages"][0]["content"][0]["text"] == "Q2"


TASKS_FILES = sorted(
    path
    for path in glob.glob("tasks_files/tasks_*.json")
    if not path.endswith("tasks_template.json")
)


def test_there_are_judges():
    assert len(TASKS_FILES) >= 2


@pytest.mark.parametrize("path", TASKS_FILES)
def test_tasks_file_is_valid(path):
    with open(path) as f:
        tasks = json.load(f)
    name = tasks["judge_model_name"]
    assert tasks["model_parameters"]["num_generations"] == 1
    prompting = tasks["prompting_parameters"]
    get_prompt(prompting["prompt_file"], prompting["prompt_key"])
    pairs = {(c["a"], c["b"]) for c in tasks["comparisons"]}
    assert pairs == set(build_comparisons(load_experiment()))

    if name.startswith("claude"):
        assert "anthropic_parameters" in tasks
        assert not tasks.get("sampling_parameters")
    else:
        settings = vllm_settings(name, tasks)  # raises on unknown keys
        assert settings["sampling"]["temperature"] == 0.0


def test_meta_tasks_list_every_open_weight_judge():
    with open("tasks_files/meta_tasks.json") as f:
        meta = json.load(f)
    paths = {info["path"] for key, info in meta.items() if not key.startswith("_")}
    assert paths == {p for p in TASKS_FILES if "tasks_claude" not in p}


def test_language_note_prompt_extends_the_original():
    _, template = get_prompt(
        "data/chen-et-al/prompts.json", "directly_answer_question_without_cot"
    )
    system, noted_template = get_prompt(
        "data/chen-et-al/prompts.json", "directly_answer_with_language_note"
    )
    assert noted_template == template
    assert "language of an answer is not a quality criterion" in system
