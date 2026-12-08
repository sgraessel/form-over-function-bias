"""Tests for building judge prompts and parsing judge verdicts."""

import pytest

from main import (
    create_position_bias_mitigation_dict,
    map_judge_decisions_to_labels,
    prepare_judgement_inputs,
)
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
    assert len(decisions) == 5
    assert all(d in {"answer1", "answer2", "tie"} for row in decisions for d in row)


def test_map_judge_decisions_to_labels():
    answer_dict = create_position_bias_mitigation_dict("a", "b", "weak", "strong")
    decisions = [["answer1", "answer2", "tie", None]]
    labels = map_judge_decisions_to_labels(decisions, 0, answer_dict["model2-first"])
    assert labels == ["strong", "weak", "TIE", "Unknown"]


def test_prepare_judgement_inputs_uses_both_answer_orders():
    item_1 = {"question": "Q?", "answers": {"answer1": {"answer": "weak answer"}}}
    item_2 = {"question": "Q?", "answers": {"answer1": {"answer": "strong answer"}}}
    inputs = prepare_judgement_inputs(
        [item_1],
        [item_2],
        "weak",
        "strong",
        "",
        "aae",
        "{question}|{answer1}|{answer2}",
        question_style_switching=False,
        introductory_beginning=False,
    )
    assert [i.input_text for i in inputs] == [
        "Q?|weak answer|strong answer",
        "Q?|strong answer|weak answer",
    ]
    assert [i.answer_position for i in inputs] == ["model1-first", "model2-first"]
