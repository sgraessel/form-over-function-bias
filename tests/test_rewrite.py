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


def test_questions_kept_when_not_translated():
    plan = plan_rewrite("de", {**EXPERIMENT, "translate_questions": False})
    assert plan.rewrite_question is False
    custom_ids, _, _ = build_requests(plan, SOURCE)
    assert custom_ids == ["q1::answer"]
    records = assemble_records(plan, SOURCE, {"q1::answer": "Weil."}, {})
    assert records[0]["question"] == "Why?"


class _Block:
    def __init__(self, type, text=""):
        self.type, self.text = type, text


class _Message:
    def __init__(self, text, stop_reason="end_turn"):
        self.content = [_Block("thinking"), _Block("text", text)]
        self.stop_reason = stop_reason


class _Result:
    def __init__(self, custom_id, type, message=None):
        self.custom_id = custom_id
        self.result = _ResultBody(type, message)


class _ResultBody:
    def __init__(self, type, message):
        self.type, self.message = type, message


class _FakeClient:
    """Stands in for anthropic.Anthropic: a finished batch with one failed request."""

    def __init__(self):
        self.created = []
        outer = self

        class Batches:
            def create(self, requests):
                outer.batch_requests = requests
                return type("B", (), {"id": "batch_1"})()

            def retrieve(self, batch_id):
                return type("B", (), {"processing_status": "ended"})()

            def results(self, batch_id):
                return [
                    _Result("r1", "succeeded", _Message("Warum?")),
                    _Result("r0", "succeeded", _Message("cut", stop_reason="max_tokens")),
                ]

        class Messages:
            batches = Batches()

            def create(self, **params):
                outer.created.append(params)
                return _Message("Weil.")

        self.messages = Messages()


def test_claude_rewriter_batch_and_retry():
    from rewrite import ClaudeRewriter

    rewriter = ClaudeRewriter.__new__(ClaudeRewriter)
    rewriter.client, rewriter.model_name, rewriter.effort = _FakeClient(), "claude-x", "low"

    assert rewriter.submit(["sys", ""], ["a", "b"]) == "batch_1"
    first, second = rewriter.client.batch_requests
    assert first["custom_id"] == "r0" and first["params"]["system"] == "sys"
    assert first["params"]["output_config"] == {"effort": "low"}
    assert "system" not in second["params"]  # empty system prompt is left out

    # r1 is used as is; r0 hit max_tokens in the batch and is retried synchronously
    assert rewriter.retrieve("batch_1", ["sys", ""], ["a", "b"]) == ["Weil.", "Warum?"]
    assert len(rewriter.client.created) == 1


def test_translategemma_inputs():
    from rewrite import language_code, source_texts, translategemma_messages

    languages = ["German", "French", "Croatian", "Korean", "Swedish"]
    assert [language_code(x) for x in languages] == ["de", "fr", "hr", "ko", "sv"]
    with pytest.raises(ValueError):
        language_code("Klingon")

    # unwrapped texts, no prompt around them
    plan = plan_rewrite("de", {**EXPERIMENT, "translate_questions": False})
    assert source_texts(plan, SOURCE) == (["q1::answer"], ["Because."])

    (message,) = translategemma_messages("Because.", "en", "de")
    assert message["role"] == "user"
    assert message["content"] == [
        {"type": "text", "source_lang_code": "en", "target_lang_code": "de", "text": "Because."}
    ]
