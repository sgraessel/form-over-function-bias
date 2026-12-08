"""Tests for writing the CSV result tables."""

import json

import pandas as pd

from evaluation.collect_results import comparison_type, write_results


def write_judgements(directory, judge, a, b, winners):
    """Write a judgements file in which question i is won by winners[i] in both orders."""
    data = {
        "metadata": {
            "variant_a": a,
            "variant_b": b,
            "answers_model": "gpt-4.1",
            "judge_model": f"org/{judge}",
        }
    }
    for i, winner in enumerate(winners):
        data[f"q{i}"] = [
            {
                "answer_order": "a-first",
                "answer1": {"label": a},
                "answer2": {"label": b},
                "extracted_decisions": [winner],
            },
            {
                "answer_order": "b-first",
                "answer1": {"label": b},
                "answer2": {"label": a},
                "extracted_decisions": [winner],
            },
        ]
    path = directory / "gpt-4.1" / judge
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{a}_vs_{b}.json").write_text(json.dumps(data))


def test_comparison_type():
    assert comparison_type("en", "en_error") == "control"
    assert comparison_type("en", "de") == "baseline"
    assert comparison_type("en_error", "de") == "error"
    assert comparison_type("de_error", "en") == "error"
    assert comparison_type("de", "es") == "pair"


def test_write_results(tmp_path):
    judgements = tmp_path / "judgements"
    write_judgements(judgements, "phi-4", "en", "de", ["en", "en", "de"])
    write_judgements(judgements, "phi-4", "en_error", "de", ["en_error", "de", "de"])
    write_results(str(judgements), str(tmp_path / "results"))

    comparisons = pd.read_csv(tmp_path / "results" / "comparisons.csv")
    assert set(comparisons.comparison_type) == {"baseline", "error"}
    assert {"win_rate_a_ci_low", "win_rate_a_ci_high", "judge_model"} <= set(
        comparisons.columns
    )

    questions = pd.read_csv(tmp_path / "results" / "questions.csv")
    assert len(questions) == 6

    error = pd.read_csv(tmp_path / "results" / "error_effect.csv").iloc[0]
    assert error.baseline_win_rate == 2 / 3
    assert error.persistence == 0.5
