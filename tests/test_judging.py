"""Tests for building judge prompts and parsing judge verdicts."""

import pytest

from main import map_judge_decisions_to_labels, prepare_judgement_inputs
from model import RandomAnswer


@pytest.fixture
def model():
    return RandomAnswer()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Some reasoning.\nAnswer1", "answer1"),
        ("**Answer2**", "answer2"),
        ("Reasoning...\n  tie  ", "tie"),
        ("Answer1\nAnswer1", "answer1"),
        ("Answer1\nAnswer2", None),  # contradictory verdicts
        ("Answer1 is better because ...", None),  # verdict must be on its own line
        ("", None),
    ],
)
def test_extract_decision(model, text, expected):
    assert model.extract_decision(text) == expected


def test_random_answer_produces_parsable_verdicts(model):
    responses = model.generate(["sys"] * 5, ["input"] * 5, num_generations=3)
    decisions = model.get_response_data(responses)["extracted_decisions"]
    assert all(d in {"answer1", "answer2", "tie"} for row in decisions for d in row)


def records(answers: dict[str, str], question: str = "Q?") -> dict:
    return {
        qid: {"question_id": qid, "question": question, "answer": a}
        for qid, a in answers.items()
    }


def test_prepare_judgement_inputs_uses_both_orders_and_question_variant():
    inputs = prepare_judgement_inputs(
        records({"q1": "english", "q2": "only in en"}),
        records({"q1": "deutsch"}, question="Frage?"),
        records({"q1": "english", "q2": "x"}, question="Question?"),
        "en",
        "de",
        "{question}|{answer1}|{answer2}",
    )
    # q2 is missing in "de" and skipped
    assert [i.input_text for i in inputs] == [
        "Question?|english|deutsch",
        "Question?|deutsch|english",
    ]
    assert [i.answer_order for i in inputs] == ["a-first", "b-first"]


def test_map_judge_decisions_to_labels():
    inputs = prepare_judgement_inputs(
        records({"q1": "en"}),
        records({"q1": "de"}),
        records({"q1": "en"}),
        "en",
        "de",
        "{answer1}",
    )
    b_first = inputs[1]
    labels = map_judge_decisions_to_labels(["answer1", "answer2", "tie", None], b_first)
    assert labels == ["de", "en", "TIE", "Unknown"]
