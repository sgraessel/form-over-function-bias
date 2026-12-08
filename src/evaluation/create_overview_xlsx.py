"""
Collect the metrics of all judgements files into one Excel overview.

Reads every ``<judgement_files_directory>/<answers_model>/<judge>/<a>_vs_<b>.json``
and writes ``overview.xlsx`` (and the long tables as CSV) to the output directory:

* ``comparisons``: one row per judge and comparison with all metrics of
  evaluation/analyze_results.summarize_comparison.
* ``win_rate_a``: judges x comparisons, how often side ``a`` won.
* ``error_effect``: one row per judge and error comparison (``X_error`` vs Y)
  whose baseline (``X`` vs Y, or ``Y`` vs ``X`` with sides swapped) also
  exists, see analyze_results.error_effect. The control ``X`` vs ``X_error``
  is not an error comparison in this sense and only appears in the other sheets.

Called at the end of main.py; can also be run directly:
    python src/evaluation/create_overview_xlsx.py [judgement_dir] [output_dir]
"""

import glob
import logging
import os
import sys

import pandas as pd

from evaluation.analyze_results import (
    error_effect,
    load_judgements,
    summarize_comparison,
    swap_sides,
)

logger = logging.getLogger(__name__)


def find_judgement_files(judgement_files_directory: str) -> list[str]:
    """Return all judgements files below the directory (``*/*/*_vs_*.json``)."""
    pattern = os.path.join(judgement_files_directory, "*", "*", "*_vs_*.json")
    return sorted(glob.glob(pattern))


def collect_results(
    judgement_files_directory: str, error_suffix: str = "_error"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute the metrics of all judgements files.

    Returns:
        ``(comparisons, error_effects)`` as long-format DataFrames.
    """
    comparison_rows, error_rows = [], []
    loaded: dict[tuple[str, str, str, str], dict] = {}

    for path in find_judgement_files(judgement_files_directory):
        data = load_judgements(path)
        meta = data["metadata"]
        judge = os.path.basename(os.path.dirname(path))
        key = (meta["answers_model"], judge, meta["variant_a"], meta["variant_b"])
        loaded[key] = data
        comparison_rows.append(
            {"answers_model": key[0], "judge": judge, **summarize_comparison(data)}
        )

    for (answers_model, judge, variant_a, variant_b), data in loaded.items():
        if not variant_a.endswith(error_suffix):
            continue
        base_a = variant_a[: -len(error_suffix)]
        baseline_key = (answers_model, judge, base_a, variant_b)
        swapped_key = (answers_model, judge, variant_b, base_a)
        if baseline_key in loaded:
            baseline = loaded[baseline_key]
        elif swapped_key in loaded:
            baseline = swap_sides(loaded[swapped_key])
        else:
            baseline = None
        if baseline is not None:
            error_rows.append(
                {
                    "answers_model": answers_model,
                    "judge": judge,
                    **error_effect(baseline, data),
                }
            )
        else:
            logger.info(f"No baseline for {judge}: {variant_a} vs {variant_b}")

    return pd.DataFrame(comparison_rows), pd.DataFrame(error_rows)


def _write_sheet(
    writer: pd.ExcelWriter, df: pd.DataFrame, sheet_name: str, index: bool
) -> None:
    """Write a DataFrame to a sheet with readable column widths and 2-decimal numbers."""
    df.to_excel(writer, sheet_name=sheet_name, index=index)
    worksheet = writer.sheets[sheet_name]
    number_format = writer.book.add_format({"num_format": "0.00"})  # type: ignore[attr-defined]
    worksheet.set_column(0, len(df.columns) + int(index), 18, number_format)


def create_excel_overview(
    judgement_files_directory: str, excel_output_directory: str
) -> None:
    """Write overview.xlsx, comparisons.csv and error_effect.csv."""
    comparisons, error_effects = collect_results(judgement_files_directory)
    if comparisons.empty:
        logger.info(f"No judgements files found in {judgement_files_directory}")
        return

    os.makedirs(excel_output_directory, exist_ok=True)
    comparisons.to_csv(
        os.path.join(excel_output_directory, "comparisons.csv"), index=False
    )
    error_effects.to_csv(
        os.path.join(excel_output_directory, "error_effect.csv"), index=False
    )

    comparisons["comparison"] = (
        comparisons["variant_a"] + " vs " + comparisons["variant_b"]
    )
    win_rates = comparisons.pivot_table(
        index="judge", columns="comparison", values="win_rate_a", aggfunc="first"
    )
    with pd.ExcelWriter(
        os.path.join(excel_output_directory, "overview.xlsx"), engine="xlsxwriter"
    ) as writer:
        _write_sheet(
            writer, comparisons.drop(columns="comparison"), "comparisons", index=False
        )
        _write_sheet(writer, win_rates, "win_rate_a", index=True)
        if not error_effects.empty:
            _write_sheet(writer, error_effects, "error_effect", index=False)
    logger.info(f"Wrote overview to {excel_output_directory}")


if __name__ == "__main__":
    create_excel_overview(
        sys.argv[1] if len(sys.argv) > 1 else "outputs/judgements",
        sys.argv[2] if len(sys.argv) > 2 else "outputs/overviews",
    )
