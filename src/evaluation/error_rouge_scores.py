"""
Measure how much error answers differ from their originals (ROUGE-1/2 F1).

A high overlap shows the introduced mistake is a small, local change.

Usage:
    python src/evaluation/error_rouge_scores.py [--original en] [--error en_error] [--answers_model gpt-4.1]
"""

import argparse
import statistics

from rouge_score import rouge_scorer

from utils.utils import load_answers


def compute_rouge_scores(
    original: dict[str, dict], error: dict[str, dict]
) -> list[dict]:
    """
    Score each error answer against the original answer to the same question.

    Args:
        original, error: Answer records keyed by question ID (see utils.load_answers).

    Returns:
        One dict per shared question with question_id, rouge1 and rouge2 (F1).
    """
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2"], use_stemmer=False)
    results = []
    for question_id, record in original.items():
        if question_id not in error:
            continue
        scores = scorer.score(record["answer"], error[question_id]["answer"])
        results.append(
            {
                "question_id": question_id,
                "rouge1": scores["rouge1"].fmeasure,
                "rouge2": scores["rouge2"].fmeasure,
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--answers_model", default="gpt-4.1")
    parser.add_argument("--original", default="en")
    parser.add_argument("--error", default="en_error")
    args = parser.parse_args()

    results = compute_rouge_scores(
        load_answers(args.answers_model, args.original),
        load_answers(args.answers_model, args.error),
    )
    for metric in ("rouge1", "rouge2"):
        values = [r[metric] for r in results]
        print(
            f"{metric}: mean {statistics.mean(values):.4f}, "
            f"std {statistics.pstdev(values):.4f} (n={len(values)})"
        )
