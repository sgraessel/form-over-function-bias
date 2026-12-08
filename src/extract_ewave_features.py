"""
Look up the grammatical features of an English variety in eWAVE.

The CSV files in data/ewave are the CLDF export of the electronic World Atlas
of Varieties of English (https://ewave-atlas.org).
"""

from typing import NamedTuple

import polars as pl


class Feature(NamedTuple):
    """An eWAVE feature: name, description, attestation and an example sentence (if any)."""

    name: str
    description: str
    attestation: float
    example: str | None


EWAVE_PATH = "data/ewave"


def extract_features(language: str) -> list[Feature]:
    """
    Return the features eWAVE rates as pervasive ("A") for ``language``.

    Args:
        language: eWAVE variety name (case-insensitive), e.g. "Indian English".

    Returns:
        The features sorted by attestation (rarest first), each with the
        variety's own example sentence if eWAVE has one.

    Raises:
        ValueError: If the name matches no variety or more than one.
    """
    langs = pl.read_csv(f"{EWAVE_PATH}/languages.csv")
    ids = langs.filter(pl.col("Name").str.to_lowercase() == language.lower())["ID"]
    if len(ids) != 1:
        raise ValueError(f"{len(ids)} matches for language {language!r}")

    values = pl.read_csv(
        f"{EWAVE_PATH}/values.csv", schema_overrides={"Example_ID": pl.String}
    )
    features = pl.read_csv(f"{EWAVE_PATH}/features.csv")
    examples = pl.read_csv(f"{EWAVE_PATH}/examples.csv")

    rows = (
        values.filter((pl.col("Language_ID") == ids[0]) & (pl.col("Value") == "A"))
        .select(
            "Parameter_ID",
            pl.col("Example_ID").str.extract(r"^(\d+)").cast(pl.Int64),
        )
        .join(
            features.select("ID", "Name", "Description", "Attestation"),
            left_on="Parameter_ID",
            right_on="ID",
        )
        .sort(
            ["Attestation", "Parameter_ID"], descending=[False, False], nulls_last=True
        )
        .join(
            examples.select(pl.col("ID").alias("Example_ID"), "Primary_Text"),
            on="Example_ID",
            how="left",
        )
        .select("Name", "Description", "Attestation", "Primary_Text")
        .rows()
    )
    return [Feature(*r) for r in rows]


def features_to_string(features: list[Feature], dialect: str) -> str:
    """
    Format eWAVE features as a prompt section.

    Each feature becomes its name, the general eWAVE example and, if
    available, an example from ``dialect``.
    """
    feature_strings = [
        f"{feature.name}:\n— General Example: {feature.description}"
        + (
            f"\n— {dialect} Example: {feature.example}"
            if feature.example is not None
            else ""
        )
        for feature in features
    ]
    return "\n\n".join(feature_strings)
