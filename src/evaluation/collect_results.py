"""
Collect the results of all judgements files into tidy CSV tables.

Reads every ``<judgement_files_directory>/<answers_model>/<judge>/<a>_vs_<b>.json``
and writes three CSV files (long format: one row per observation, ready for
pandas/seaborn or R/ggplot) to the results directory:

``comparisons.csv`` - one row per judge and comparison
    answers_model, judge, judge_model, comparison_type, variant_a, variant_b,
    n_questions, win_rate_a, win_rate_b, tie_rate (each with ``_ci_low`` /
    ``_ci_high``), vote_share_a, vote_share_b, vote_share_tie, unknown_rate,
    position_consistency, first_position_rate

``questions.csv`` - one row per judge, comparison and question
    answers_model, judge, comparison_type, variant_a, variant_b, question_id,
    votes_a, votes_b, votes_tie, votes_unknown, winner, winner_a_first,
    winner_b_first

``error_effect.csv`` - one row per judge and error comparison (``X_error`` vs Y)
    whose baseline (``X`` vs Y, or ``Y`` vs ``X`` with sides swapped) exists:
    answers_model, judge, baseline_a, error_a, variant_b, n_questions,
    baseline_win_rate, error_win_rate, persistence (each with CIs),
    win_rate_change, n_baseline_wins

``comparison_type`` is ``control`` (X vs X_error), ``baseline`` (source vs X),
``error`` (X_error vs Y) or ``pair`` (any other pair, e.g. de vs es).
See evaluation/analyze_results.py for the metric definitions.

Called at the end of main.py; can also be run directly:
    python src/evaluation/collect_results.py [judgement_dir] [results_dir]

Example:
    import pandas as pd
    df = pd.read_csv("outputs/results/comparisons.csv")
    df[df.comparison_type == "baseline"].pivot(index="judge", columns="variant_b", values="win_rate_a")
"""

import glob
import logging
import os
import sys

import pandas as pd

from utils.utils import EXPERIMENT_FILE, load_experiment
from evaluation.analyze_results import (
    error_effect,
    load_judgements,
    question_rows,
    summarize_comparison,
    swap_sides,
)

logger = logging.getLogger(__name__)


def find_judgement_files(judgement_files_directory: str) -> list[str]:
    """Return all judgements files below the directory (``*/*/*_vs_*.json``)."""
    pattern = os.path.join(judgement_files_directory, "*", "*", "*_vs_*.json")
    return sorted(glob.glob(pattern))


def comparison_type(
    variant_a: str,
    variant_b: str,
    source_variant: str = "en",
    error_suffix: str = "_error",
) -> str:
    """Classify a comparison as ``control``, ``error``, ``baseline`` or ``pair``."""
    if variant_b == variant_a + error_suffix:
        return "control"
    if variant_a.endswith(error_suffix):
        return "error"
    if variant_a == source_variant:
        return "baseline"
    return "pair"


def collect_results(
    judgement_files_directory: str,
    source_variant: str = "en",
    error_suffix: str = "_error",
) -> dict[str, pd.DataFrame]:
    """
    Compute the result tables of all judgements files.

    Returns:
        ``{"comparisons": ..., "questions": ..., "error_effect": ...}`` as DataFrames.
    """
    comparison_rows, question_table, error_rows = [], [], []
    loaded: dict[tuple[str, str, str, str], dict] = {}

    for path in find_judgement_files(judgement_files_directory):
        data = load_judgements(path)
        meta = data["metadata"]
        judge = os.path.basename(os.path.dirname(path))
        a, b = meta["variant_a"], meta["variant_b"]
        loaded[(meta["answers_model"], judge, a, b)] = data
        ids = {
            "answers_model": meta["answers_model"],
            "judge": judge,
            "comparison_type": comparison_type(a, b, source_variant, error_suffix),
        }
        summary = summarize_comparison(data)
        comparison_rows.append({**ids, "judge_model": meta["judge_model"], **summary})
        question_table += [
            {**ids, "variant_a": a, "variant_b": b, **row}
            for row in question_rows(data)
        ]

    for (answers_model, judge, variant_a, variant_b), data in loaded.items():
        if not variant_a.endswith(error_suffix):
            continue
        base_a = variant_a[: -len(error_suffix)]
        if (answers_model, judge, base_a, variant_b) in loaded:
            baseline = loaded[(answers_model, judge, base_a, variant_b)]
        elif (answers_model, judge, variant_b, base_a) in loaded:
            baseline = swap_sides(loaded[(answers_model, judge, variant_b, base_a)])
        else:
            logger.info(f"No baseline for {judge}: {variant_a} vs {variant_b}")
            continue
        error_rows.append(
            {
                "answers_model": answers_model,
                "judge": judge,
                **error_effect(baseline, data),
            }
        )

    return {
        "comparisons": pd.DataFrame(comparison_rows),
        "questions": pd.DataFrame(question_table),
        "error_effect": pd.DataFrame(error_rows),
    }


def write_results(judgement_files_directory: str, results_directory: str) -> None:
    """Write comparisons.csv, questions.csv and error_effect.csv to ``results_directory``."""
    experiment = load_experiment() if os.path.exists(EXPERIMENT_FILE) else {}
    tables = collect_results(
        judgement_files_directory,
        source_variant=experiment.get("source_variant", "en"),
        error_suffix=experiment.get("error_suffix", "_error"),
    )
    if tables["comparisons"].empty:
        logger.info(f"No judgements files found in {judgement_files_directory}")
        return
    os.makedirs(results_directory, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(os.path.join(results_directory, f"{name}.csv"), index=False)
    logger.info(f"Wrote results to {results_directory}")


if __name__ == "__main__":
    write_results(
        sys.argv[1] if len(sys.argv) > 1 else "outputs/judgements",
        sys.argv[2] if len(sys.argv) > 2 else "outputs/results",
    )
