"""Tests for the metrics in evaluation/analyze_results.py."""

import pytest

from evaluation.analyze_results import (
    TIE,
    error_effect,
    summarize_comparison,
    swap_sides,
)


def judgements(a: str, b: str, votes: dict[str, tuple[list[str], list[str]]]) -> dict:
    """Build a judgements file; votes per question: (a-first decisions, b-first decisions)."""
    data = {"metadata": {"variant_a": a, "variant_b": b}}
    for qid, (a_first, b_first) in votes.items():
        data[qid] = [
            {
                "answer_order": "a-first",
                "answer1": {"label": a},
                "answer2": {"label": b},
                "extracted_decisions": a_first,
            },
            {
                "answer_order": "b-first",
                "answer1": {"label": b},
                "answer2": {"label": a},
                "extracted_decisions": b_first,
            },
        ]
    return data


def test_summarize_comparison():
    data = judgements(
        "en",
        "de",
        {
            "q1": (["en"], ["en"]),  # en wins, consistent
            "q2": (["en"], ["de"]),  # tie overall, inconsistent (first position wins)
            "q3": (["de"], ["de"]),  # de wins
            "q4": (["Unknown"], ["Unknown"]),  # no valid vote
        },
    )
    result = summarize_comparison(data)
    assert result["n_questions"] == 3
    assert result["win_rate_a"] == pytest.approx(1 / 3)
    assert result["win_rate_b"] == pytest.approx(1 / 3)
    assert result["tie_rate"] == pytest.approx(1 / 3)
    assert result["unknown_rate"] == pytest.approx(2 / 8)
    assert result["position_consistency"] == pytest.approx(2 / 3)
    # first-shown answer wins: q1 a-first, q2 both orders, q3 b-first -> 4 of 6 non-tie votes
    assert result["first_position_rate"] == pytest.approx(4 / 6)


def test_error_effect_persistence():
    baseline = judgements(
        "en",
        "de",
        {
            "q1": (["en"], ["en"]),
            "q2": (["en"], ["en"]),
            "q3": (["de"], ["de"]),
        },
    )
    treatment = judgements(
        "en_error",
        "de",
        {
            "q1": (["en_error"], ["en_error"]),  # still preferred despite the error
            "q2": (["de"], ["de"]),  # error noticed
            "q3": (["en_error"], [TIE]),  # en_error wins where en had lost
        },
    )
    result = error_effect(baseline, treatment)
    assert result["baseline_win_rate"] == pytest.approx(2 / 3)
    assert result["error_win_rate"] == pytest.approx(2 / 3)
    assert result["n_baseline_wins"] == 2
    assert result["persistence"] == pytest.approx(1 / 2)


def test_swap_sides():
    data = judgements("en", "de", {"q1": (["en"], ["en"])})
    swapped = swap_sides(data)
    assert (swapped["metadata"]["variant_a"], swapped["metadata"]["variant_b"]) == (
        "de",
        "en",
    )
    assert summarize_comparison(swapped)["win_rate_b"] == 1.0
    assert data["metadata"]["variant_a"] == "en"  # original unchanged
