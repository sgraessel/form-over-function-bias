"""Tests for path helpers in utils/utils.py."""

from utils.utils import get_answers_path, get_judgements_path, load_answers


def test_get_judgements_path(tmp_path):
    path = get_judgements_path(
        str(tmp_path), "gpt-4.1", "microsoft/phi-4", "en_error", "de"
    )
    assert path == str(tmp_path / "gpt-4.1" / "phi-4" / "en_error_vs_de.json")
    assert (tmp_path / "gpt-4.1" / "phi-4").is_dir()


def test_answer_files_in_repository_are_aligned():
    en = load_answers("gpt-4.1", "en")
    en_error = load_answers("gpt-4.1", "en_error")
    assert get_answers_path("gpt-4.1", "en") == "data/answers/gpt-4.1/en.jsonl"
    assert en.keys() == en_error.keys()
    assert all(en[q]["answer_id"] == en_error[q]["answer_id"] for q in en)
