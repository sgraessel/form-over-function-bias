"""Tests for path helpers in utils/utils.py."""

from utils.utils import get_file_path, get_judgements_path


def test_get_file_path_prefers_existing_jsonl(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/generated_answers").mkdir(parents=True)
    (tmp_path / "data/generated_answers/gpt-4.1-answers_aae.jsonl").touch()

    assert (
        get_file_path("gpt-4.1", "aae")
        == "data/generated_answers/gpt-4.1-answers_aae.jsonl"
    )
    # no file at all: the .json path is returned
    assert get_file_path("other") == "data/generated_answers/other-answers.json"


def test_get_judgements_path(tmp_path):
    path = get_judgements_path(
        str(tmp_path), "gpt-4.1", "aae", "Qwen2-7B", "microsoft/phi-4"
    )
    assert path == str(tmp_path / "gpt-4.1_aae" / "vs_Qwen2-7B" / "phi-4")
