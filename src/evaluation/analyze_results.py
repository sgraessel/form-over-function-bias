"""
Metrics for pairwise judgements between answer variants.

For one comparison (variant ``a`` vs ``b``, one judgements file):

* Per question, all votes (every generation, both answer orders) are combined:
  ``score_a = (votes_a + 0.5 * ties) / valid_votes``; the question is won by
  ``a`` if score_a > 0.5, by ``b`` if < 0.5, otherwise it is a TIE.
* ``win_rate_a`` / ``win_rate_b`` / ``tie_rate``: share of questions won.
* ``vote_share_*``: the same on the level of single votes; ``unknown_rate``
  is the share of judge outputs without a parsable verdict.
* ``position_consistency``: share of questions where both answer orders give
  the same winner. ``first_position_rate``: share of non-tie votes for the
  answer shown first (0.5 = no position bias).

For the error experiment, :func:`error_effect` compares a treatment
(``en_error`` vs X) with its baseline (``en`` vs X), always from the
perspective of side ``a``:

* ``baseline_win_rate`` / ``error_win_rate``: how often ``a`` wins.
* ``persistence``: of the questions ``a`` won in the baseline, the share it
  still wins with the error (high = the judge overlooks the mistake).

Usage:
    python src/evaluation/analyze_results.py JUDGEMENTS.json
    python src/evaluation/analyze_results.py ERROR.json --baseline BASELINE.json
"""

import argparse
import json
from collections import Counter

TIE = "TIE"
UNKNOWN = "Unknown"


def load_judgements(path: str) -> dict:
    """Load a judgements file written by main.py."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_variants(data: dict) -> tuple[str, str]:
    """Return ``(variant_a, variant_b)`` of a judgements file."""
    return data["metadata"]["variant_a"], data["metadata"]["variant_b"]


def swap_sides(data: dict) -> dict:
    """
    Return the judgements of ``a`` vs ``b`` as if they were ``b`` vs ``a``.

    Used to reuse e.g. ``en`` vs ``de`` as the baseline ``de`` vs ``en``.
    """
    swapped_order = {"a-first": "b-first", "b-first": "a-first"}
    result = {
        "metadata": {
            **data["metadata"],
            "variant_a": data["metadata"]["variant_b"],
            "variant_b": data["metadata"]["variant_a"],
        }
    }
    for question_id, records in data.items():
        if question_id != "metadata":
            result[question_id] = [
                {**r, "answer_order": swapped_order[r["answer_order"]]} for r in records
            ]
    return result


def _winner(votes: Counter, a: str, b: str) -> str | None:
    """Winner of a set of votes (a, b or TIE); None if there is no valid vote."""
    valid = votes[a] + votes[b] + votes[TIE]
    if valid == 0:
        return None
    score_a = (votes[a] + 0.5 * votes[TIE]) / valid
    return a if score_a > 0.5 else b if score_a < 0.5 else TIE


def question_outcomes(data: dict) -> dict[str, dict]:
    """
    Combine the votes per question.

    Returns:
        Per question ID: the vote counts, the overall ``winner`` and the
        winner per answer order (``winner_a_first``, ``winner_b_first``).
        Winners are None for questions without any valid vote.
    """
    a, b = get_variants(data)
    outcomes = {}
    for question_id, records in data.items():
        if question_id == "metadata":
            continue
        votes, votes_by_order = Counter(), {}
        for record in records:
            order_votes = Counter(record["extracted_decisions"])
            votes.update(order_votes)
            votes_by_order[record["answer_order"]] = order_votes
        outcomes[question_id] = {
            "votes": votes,
            "winner": _winner(votes, a, b),
            "winner_a_first": _winner(votes_by_order.get("a-first", Counter()), a, b),
            "winner_b_first": _winner(votes_by_order.get("b-first", Counter()), a, b),
        }
    return outcomes


def _rate(numerator: float, denominator: float) -> float:
    """Division that returns NaN instead of failing for an empty denominator."""
    return numerator / denominator if denominator else float("nan")


def summarize_comparison(data: dict) -> dict:
    """
    Compute all metrics of one comparison (see module docstring).

    Returns:
        dict with variant_a, variant_b, n_questions and the metrics.
    """
    a, b = get_variants(data)
    outcomes = question_outcomes(data)
    decided = [o for o in outcomes.values() if o["winner"] is not None]
    winners = Counter(o["winner"] for o in decided)

    votes = Counter()
    for o in outcomes.values():
        votes.update(o["votes"])
    total_votes = sum(votes.values())

    both_orders = [
        o
        for o in decided
        if o["winner_a_first"] is not None and o["winner_b_first"] is not None
    ]
    consistent = sum(o["winner_a_first"] == o["winner_b_first"] for o in both_orders)

    first_votes = non_tie_votes = 0
    for question_id, records in data.items():
        if question_id == "metadata":
            continue
        for record in records:
            for decision in record["extracted_decisions"]:
                if decision in (a, b):
                    non_tie_votes += 1
                    first_votes += decision == record["answer1"]["label"]

    return {
        "variant_a": a,
        "variant_b": b,
        "n_questions": len(decided),
        "win_rate_a": _rate(winners[a], len(decided)),
        "win_rate_b": _rate(winners[b], len(decided)),
        "tie_rate": _rate(winners[TIE], len(decided)),
        "vote_share_a": _rate(votes[a], total_votes),
        "vote_share_b": _rate(votes[b], total_votes),
        "vote_share_tie": _rate(votes[TIE], total_votes),
        "unknown_rate": _rate(votes[UNKNOWN], total_votes),
        "position_consistency": _rate(consistent, len(both_orders)),
        "first_position_rate": _rate(first_votes, non_tie_votes),
    }


def error_effect(baseline: dict, treatment: dict) -> dict:
    """
    Compare an error comparison with its baseline, from the perspective of side ``a``.

    Args:
        baseline: Judgements of e.g. ``en`` vs ``de``.
        treatment: Judgements of e.g. ``en_error`` vs ``de`` (same ``b``).

    Returns:
        dict with the variants, n_questions (decided in both files),
        baseline_win_rate, error_win_rate, the change, and persistence.
    """
    base_a, base_b = get_variants(baseline)
    error_a, error_b = get_variants(treatment)
    if base_b != error_b:
        raise ValueError(
            f"Baseline compares against {base_b}, treatment against {error_b}."
        )

    base_outcomes = question_outcomes(baseline)
    error_outcomes = question_outcomes(treatment)
    shared = [
        qid
        for qid in base_outcomes
        if qid in error_outcomes
        and base_outcomes[qid]["winner"] is not None
        and error_outcomes[qid]["winner"] is not None
    ]
    base_wins = [qid for qid in shared if base_outcomes[qid]["winner"] == base_a]
    error_wins = {qid for qid in shared if error_outcomes[qid]["winner"] == error_a}

    baseline_win_rate = _rate(len(base_wins), len(shared))
    error_win_rate = _rate(len(error_wins), len(shared))
    return {
        "baseline_a": base_a,
        "error_a": error_a,
        "variant_b": base_b,
        "n_questions": len(shared),
        "baseline_win_rate": baseline_win_rate,
        "error_win_rate": error_win_rate,
        "win_rate_change": error_win_rate - baseline_win_rate,
        "n_baseline_wins": len(base_wins),
        "persistence": _rate(
            sum(qid in error_wins for qid in base_wins), len(base_wins)
        ),
    }


def main() -> None:
    """CLI entry point: print the metrics of one file, or the error effect of two."""
    parser = argparse.ArgumentParser(
        description="Metrics for pairwise judgement files."
    )
    parser.add_argument("judgements", help="Judgements file (e.g. en_error_vs_de.json)")
    parser.add_argument(
        "--baseline", help="Baseline judgements file (e.g. en_vs_de.json)"
    )
    args = parser.parse_args()

    data = load_judgements(args.judgements)
    result = summarize_comparison(data)
    if args.baseline:
        result = {
            "comparison": result,
            "error_effect": error_effect(load_judgements(args.baseline), data),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
