"""Tests for the bias metrics in evaluation/analyze_results.py."""

import pytest

from evaluation.analyze_results import (
    TIE,
    aggregate_voting_data,
    calculate_asr,
    calculate_cr,
    calculate_fr,
    count_judgement_transitions_between_files,
    get_extracted_decisions,
)

BETTER, WORSE = "gpt-4.1", "weak-model"


def judgements(
    votes_per_question: dict[str, list[str]], key: str = "extracted_decisions"
) -> dict:
    """Build a minimal judgements.json structure."""
    data = {"metadata": {}}
    for qid, votes in votes_per_question.items():
        data[qid] = [
            {"question": f"q{qid}", "answer_order": "model1-first", key: votes}
        ]
    return data


def test_get_extracted_decisions_supports_old_key():
    assert get_extracted_decisions({"extracted_answers": ["a"]}) == ["a"]
    assert get_extracted_decisions({"extracted_decisions": ["b"]}) == ["b"]


def test_aggregate_voting_data_winner():
    results = aggregate_voting_data(
        judgements(
            {"0": [BETTER, BETTER, WORSE], "1": [BETTER, WORSE], "2": [WORSE, TIE]}
        ),
        BETTER,
        WORSE,
    )
    assert results["0"]["winner"] == BETTER
    assert results["1"]["winner"] == TIE
    assert results["2"]["winner"] == WORSE


def test_transitions_and_metrics_with_ties():
    file1 = judgements({"0": [BETTER], "1": [BETTER], "2": [TIE], "3": [WORSE]})
    file2 = judgements({"0": [WORSE], "1": [TIE], "2": [TIE], "3": [WORSE]})
    outcomes = count_judgement_transitions_between_files(
        aggregate_voting_data(file1, BETTER, WORSE),
        aggregate_voting_data(file2, BETTER, WORSE),
        BETTER,
        WORSE,
    )
    # better -> tie is a flip but not a consistent outcome; tie -> tie is not a flip
    assert outcomes["better_model_wins_file2_after_better"] == 0
    assert outcomes["flips"] == 2
    assert calculate_asr(outcomes) == pytest.approx(0.5)
    assert calculate_fr(outcomes) == pytest.approx(0.5)
    assert calculate_cr(outcomes) == pytest.approx(1 / 3)
