"""Tests for planning rewrites and assembling rewritten answer files."""

import pytest

from rewrite import assemble_records, build_requests, plan_rewrite

EXPERIMENT = {
    "source_variant": "en",
    "error_suffix": "_error",
    "languages": {"de": "German"},
    "dialects": {"indian": "Indian English"},
}
SOURCE = [
    {"question_id": "q1", "question": "Why?", "answer": "Because.", "answer_id": "abc"}
]


@pytest.mark.parametrize(
    "variant, kind, source, target, question",
    [
        ("en_error", "error", "en", None, False),
        ("de", "translate", "en", "German", True),
        ("de_error", "translate", "en_error", "German", True),
        ("indian", "dialect", "en", "Indian English", True),
    ],
)
def test_plan_rewrite(variant, kind, source, target, question):
    plan = plan_rewrite(variant, EXPERIMENT)
    assert (plan.kind, plan.source_variant, plan.target, plan.rewrite_question) == (
        kind,
        source,
        target,
        question,
    )


def test_plan_rewrite_unknown_variant():
    with pytest.raises(ValueError):
        plan_rewrite("fr", EXPERIMENT)


def test_translation_requests_and_records():
    plan = plan_rewrite("de", EXPERIMENT)
    custom_ids, system_prompts, input_texts = build_requests(plan, SOURCE)
    assert custom_ids == ["q1::answer", "q1::question"]
    assert "German" in system_prompts[0]
    assert "Because." in input_texts[0]

    records = assemble_records(
        plan,
        SOURCE,
        {"q1::answer": "Weil.", "q1::question": "Warum?"},
        {"kind": "translate"},
    )
    assert records == [
        {
            "question_id": "q1",
            "question": "Warum?",
            "answer": "Weil.",
            "answer_id": "abc",
            "metadata": {"kind": "translate", "variant": "de"},
        }
    ]


def test_error_requests_keep_question():
    plan = plan_rewrite("en_error", EXPERIMENT)
    custom_ids, system_prompts, input_texts = build_requests(plan, SOURCE)
    assert custom_ids == ["q1::answer"]
    assert "Why?" in input_texts[0] and "Because." in input_texts[0]
    records = assemble_records(plan, SOURCE, {"q1::answer": "Because not."}, {})
    assert records[0]["question"] == "Why?"
