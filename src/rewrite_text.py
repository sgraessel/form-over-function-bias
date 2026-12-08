"""
Rewrite answers into another variety of English with the OpenAI Batch API.

The rewriting prompt lists the grammatical features that eWAVE marks as
pervasive ("A") for the target variety (see extract_ewave_features.py).
This script only *submits* the batch: the request file and a metadata file
(with the batch ID) are written next to the source file; results have to be
downloaded once the batch has finished.

Usage:
    python src/rewrite_text.py   # arguments are set in __main__
"""

import json
from pathlib import Path

from openai import OpenAI

from extract_ewave_features import Feature, extract_features
from prompts import src_text, translation_prompt_long
from utils.utils import load_config, read_jsonl_file


def rewrite_answers(
    model_name_or_path: str = "gpt-6-luna",
    src_file: str = "data/generated_answers/gpt-4.1-answers.json",
    target_language: str = "Indian English",
    limit: int | None = 5,
) -> None:
    """
    Submit an OpenAI batch that rewrites ``answer1`` of every entry.

    Args:
        model_name_or_path: OpenAI model used for rewriting.
        src_file: JSON Lines answers file to rewrite.
        target_language: eWAVE variety name, e.g. "Indian English".
        limit: Only rewrite the first ``limit`` answers (None = all). The
            default of 5 is for testing prompts cheaply.
    """

    api_key = load_config("config.yml")["openai_key"]
    client = OpenAI(api_key=api_key)

    # Load original answers
    original_dicts = read_jsonl_file(src_file)

    # Extract texts and IDs
    texts = [
        (
            entry["answers"]["answer1"]["answer"],
            entry["answers"]["answer1"]["answer_id"],
        )
        for entry in original_dicts[:limit]
    ]
    # texts = [
    #     (
    #         entry["prompt"],
    #         entry["answers"]["answer1"]["answer_id"],
    #     )
    #     for entry in original_dicts[:5]
    # ]
    # Build the shared instruction
    raw_features = extract_features(target_language)
    features = features_to_string(raw_features, target_language)

    instruction = translation_prompt_long(target_language, features)

    # Prepare paths
    src_path = Path(src_file)
    batch_input_path = src_path.with_name(
        f"{src_path.stem}_{target_language.replace(' ', '_')}_batch_input.jsonl"
    )
    metadata_path = src_path.with_name(
        f"{src_path.stem}_{target_language.replace(' ', '_')}_metadata.json"
    )

    # Build JSONL requests
    with open(batch_input_path, "w", encoding="utf-8") as f:
        for answer, answer_id in texts:
            request = {
                "custom_id": answer_id,
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": model_name_or_path,
                    "instructions": instruction,
                    "input": src_text(answer),
                    "max_output_tokens": 2000,
                },
            }
            f.write(json.dumps(request, ensure_ascii=False) + "\n")

    # Upload the JSONL file
    with open(batch_input_path, "rb") as batch_input_file:
        batch_file = client.files.create(file=batch_input_file, purpose="batch")

    # Submit the batch
    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/responses",
        completion_window="24h",
        metadata={
            "target_language": target_language,
            "translation_model": model_name_or_path,
        },
    )

    # Save metadata for later retrieval
    metadata = {
        "answer_model": "gpt-4.1",
        "translation_model": model_name_or_path,
        "translation_prompt": instruction,
        "target_language": target_language,
        "batch_id": batch.id,
        "input_file_id": batch_file.id,
        "batch_input_path": str(batch_input_path),
        "status": batch.status,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"Batch submitted successfully.")
    print(f"Batch ID: {batch.id}")
    print(f"Status: {batch.status}")
    print(f"Metadata saved to: {metadata_path}")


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


if __name__ == "__main__":
    rewrite_answers(
        model_name_or_path="gpt-4o-mini",
        src_file="data/generated_answers/gpt-4.1-answers.jsonl",
        target_language="Hong Kong English",
    )
