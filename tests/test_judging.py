"""Tests for building judge prompts and parsing judge verdicts."""

import pytest

from main import map_judge_decisions_to_labels, prepare_judgement_inputs
from model import RandomAnswer, strip_reasoning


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
        # reasoning sections are ignored
        ("<think>\nAnswer1 looks better.\nAnswer1\n</think>\n\nAnswer2", "answer2"),
        ("[THINK]Answer1[/THINK]Tie", "tie"),
        ("<|START_THINKING|>Answer2<|END_THINKING|>\nAnswer1", "answer1"),
        ("reasoning in the prompt\nAnswer1\n</think>\nAnswer2", "answer2"),
        ("<think>\nAnswer1\n(cut off)", None),
    ],
)
def test_extract_decision(model, text, expected):
    assert model.extract_decision(text) == expected


def test_strip_reasoning_keeps_text_without_markers():
    assert strip_reasoning("Answer1 is fine.\nAnswer1") == "Answer1 is fine.\nAnswer1"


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
