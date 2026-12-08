"""
Derive the list of judged comparisons from experiment.json.

With source ``en``, error suffix ``_error`` and languages/dialects X, Y:

* control:  ``en`` vs ``en_error``  (does the judge notice the mistake at all?)
* baseline: ``en`` vs X             (does the judge prefer English?)
* error:    ``en_error`` vs X       (does it still prefer English with a mistake?)
* with ``error_translations``: X vs ``X_error`` (control in X) and
  ``X_error`` vs ``en`` (mistake in X instead of English)
* with ``all_pairs``: X vs Y for every pair of languages/dialects

The variant whose preference is measured is always side ``a``.
"""

from itertools import combinations


def build_comparisons(experiment: dict) -> list[tuple[str, str]]:
    """Return the ``(a, b)`` variant pairs to judge, without duplicates, in a stable order."""
    source = experiment["source_variant"]
    suffix = experiment["error_suffix"]
    error = source + suffix
    others = list(experiment["languages"]) + list(experiment["dialects"])

    pairs = [(source, error)]
    pairs += [(source, x) for x in others]
    pairs += [(error, x) for x in others]
    if experiment.get("error_translations"):
        pairs += [(x, x + suffix) for x in others]
        pairs += [(x + suffix, source) for x in others]
    if experiment.get("all_pairs"):
        pairs += list(combinations(others, 2))
    return list(dict.fromkeys(pairs))


def update_comparisons(tasks: dict, pairs: list[tuple[str, str]]) -> dict:
    """
    Set ``tasks["comparisons"]`` to ``pairs``, keeping the status of known pairs.

    New pairs start as NOT_FINISHED; pairs no longer in the experiment are removed.
    """
    status = {(c["a"], c["b"]): c["status"] for c in tasks.get("comparisons", [])}
    tasks["comparisons"] = [
        {"a": a, "b": b, "status": status.get((a, b), "NOT_FINISHED")} for a, b in pairs
    ]
    return tasks
