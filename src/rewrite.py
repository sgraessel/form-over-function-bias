"""
Create answer variants (translations, error answers, dialects) with the OpenAI API.

What a variant is made from follows from its ID and experiment.json:

* ``<source><error_suffix>`` (e.g. ``en_error``): the source answers with one
  introduced mistake (``error_prompt``). The question is kept.
* a key of ``languages`` (e.g. ``de``): question and answer translated from
  the source variant (``translation_prompt``).
* a key of ``dialects``: question and answer rewritten into that variety of
  English with its eWAVE features (``dialect_prompt``).
* ``<language or dialect><error_suffix>`` (e.g. ``de_error``): the English
  error answers translated/rewritten the same way, so the mistake is kept.

Usage (from the repository root):
    python src/rewrite.py preview de            # 3 answers, synchronous, nothing saved to data/
    python src/rewrite.py submit de             # submit a Batch API job for all answers
    python src/rewrite.py retrieve de           # once finished: write data/answers/<model>/de.jsonl

Batch bookkeeping is stored in outputs/rewrites/. ``submit --limit N`` only
rewrites N answers; its results go to outputs/rewrites/previews/ instead of data/.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

from extract_ewave_features import extract_features, features_to_string
from model import OpenAIModel, get_model
from prompts import dialect_prompt, error_prompt, src_text, translation_prompt
from utils.utils import (
    get_answers_path,
    load_config,
    load_experiment,
    read_jsonl_file,
    write_jsonl_file,
)

REWRITE_DIR = "outputs/rewrites"
PREVIEW_DIR = os.path.join(REWRITE_DIR, "previews")
MAX_OUTPUT_TOKENS = 2000


@dataclass
class RewritePlan:
    """
    How to create one answer variant.

    Attributes:
        variant: ID of the variant to create.
        kind: ``"translate"``, ``"dialect"`` or ``"error"``.
        source_variant: Variant the texts are taken from.
        target: Language or eWAVE variety name (None for ``"error"``).
        rewrite_question: Whether the question is rewritten too.
    """

    variant: str
    kind: str
    source_variant: str
    target: str | None
    rewrite_question: bool


def plan_rewrite(variant: str, experiment: dict) -> RewritePlan:
    """
    Work out how ``variant`` is created from the variant definitions in experiment.json.

    Raises:
        ValueError: If the variant is not defined in experiment.json.
    """
    source = experiment["source_variant"]
    suffix = experiment["error_suffix"]
    languages, dialects = experiment["languages"], experiment["dialects"]

    if variant == source + suffix:
        return RewritePlan(variant, "error", source, None, rewrite_question=False)

    base, is_error = variant, False
    if variant.endswith(suffix):
        base, is_error = variant[: -len(suffix)], True
    origin = source + suffix if is_error else source

    if base in languages:
        return RewritePlan(variant, "translate", origin, languages[base], True)
    if base in dialects:
        return RewritePlan(variant, "dialect", origin, dialects[base], True)
    raise ValueError(
        f"Unknown variant '{variant}'. Add it to 'languages' or 'dialects' in experiment.json."
    )


def build_requests(
    plan: RewritePlan, source_records: list[dict]
) -> tuple[list[str], list[str], list[str]]:
    """
    Build the rewriting requests for all source records.

    Returns:
        ``(custom_ids, system_prompts, input_texts)``; custom IDs are
        ``<question_id>::answer`` and ``<question_id>::question``.
    """
    if plan.kind == "translate":
        system_prompt = translation_prompt(plan.target)
    elif plan.kind == "dialect":
        features = features_to_string(extract_features(plan.target), plan.target)
        system_prompt = dialect_prompt(plan.target, features)
    else:
        system_prompt = ""

    custom_ids, system_prompts, input_texts = [], [], []
    for record in source_records:
        qid = record["question_id"]
        if plan.kind == "error":
            texts = {"answer": error_prompt(record["question"], record["answer"])}
        else:
            texts = {"answer": src_text(record["answer"])}
            if plan.rewrite_question:
                texts["question"] = src_text(record["question"])
        for field, text in texts.items():
            custom_ids.append(f"{qid}::{field}")
            system_prompts.append(system_prompt)
            input_texts.append(text)
    return custom_ids, system_prompts, input_texts


def assemble_records(
    plan: RewritePlan,
    source_records: list[dict],
    outputs_by_id: dict[str, str],
    metadata: dict,
) -> list[dict]:
    """Combine source records and rewritten texts into records of the new variant."""
    records = []
    for record in source_records:
        qid = record["question_id"]
        records.append(
            {
                "question_id": qid,
                "question": outputs_by_id.get(f"{qid}::question", record["question"]),
                "answer": outputs_by_id[f"{qid}::answer"],
                "answer_id": record["answer_id"],
                "metadata": {**metadata, "variant": plan.variant},
            }
        )
    return records


def _get_openai_model(model_name: str, config: dict, job_id: str) -> OpenAIModel:
    """Create an OpenAIModel whose batch state is stored in REWRITE_DIR."""
    model = get_model(
        model_name, {**config, "openai_batch_state_path": REWRITE_DIR}, job_id=job_id
    )
    if not isinstance(model, OpenAIModel):
        raise ValueError(
            f"Rewriting needs an OpenAI model (gpt-*), got '{model_name}'."
        )
    return model


def _load_source(plan: RewritePlan, experiment: dict, limit: int | None) -> list[dict]:
    """Load the records of the plan's source variant (the first ``limit`` only)."""
    path = get_answers_path(experiment["answers_model"], plan.source_variant)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Source variant missing: {path}. Create it first.")
    return read_jsonl_file(path)[:limit]


def _meta_path(variant: str) -> str:
    """Bookkeeping file of the last batch submitted for ``variant``."""
    return os.path.join(REWRITE_DIR, f"{variant}.json")


def preview(
    variant: str, model_name: str, limit: int, config: dict, experiment: dict
) -> str:
    """Rewrite the first ``limit`` answers synchronously and save them to PREVIEW_DIR."""
    plan = plan_rewrite(variant, experiment)
    source_records = _load_source(plan, experiment, limit)
    custom_ids, system_prompts, input_texts = build_requests(plan, source_records)

    model = _get_openai_model(model_name, config, job_id=f"preview_{variant}")
    outputs = model.generate(
        system_prompts, input_texts, max_output_tokens=MAX_OUTPUT_TOKENS
    )
    outputs_by_id = {cid: out[0] for cid, out in zip(custom_ids, outputs)}
    records = assemble_records(
        plan,
        source_records,
        outputs_by_id,
        {**asdict(plan), "rewrite_model": model_name},
    )
    path = os.path.join(PREVIEW_DIR, f"{variant}.jsonl")
    write_jsonl_file(path, records)
    return path


def submit(
    variant: str, model_name: str, limit: int | None, config: dict, experiment: dict
) -> str:
    """Submit a Batch API job for ``variant`` and save its bookkeeping file."""
    plan = plan_rewrite(variant, experiment)
    source_records = _load_source(plan, experiment, limit)
    custom_ids, system_prompts, input_texts = build_requests(plan, source_records)

    job_id = f"rewrite_{variant}_{time.strftime('%Y%m%d_%H%M%S')}"
    model = _get_openai_model(model_name, config, job_id)
    batch_id = model.submit_batch(
        system_prompts,
        input_texts,
        custom_ids=custom_ids,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    meta = {
        "plan": asdict(plan),
        "rewrite_model": model_name,
        "job_id": job_id,
        "batch_id": batch_id,
        "limit": limit,
        "answers_model": experiment["answers_model"],
        "system_prompt": system_prompts[0],
        "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(REWRITE_DIR, exist_ok=True)
    with open(_meta_path(variant), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return batch_id


def retrieve(variant: str, config: dict, overwrite: bool = False) -> str:
    """
    Collect a finished batch and write the variant's answer file.

    Full runs go to data/answers/<answers_model>/<variant>.jsonl (only
    overwritten with ``overwrite``); runs with ``--limit`` go to PREVIEW_DIR.

    Returns:
        The path of the written file.
    """
    with open(_meta_path(variant), "r", encoding="utf-8") as f:
        meta = json.load(f)
    plan = RewritePlan(**meta["plan"])

    if meta["limit"] is None:
        path = get_answers_path(meta["answers_model"], variant)
        if os.path.exists(path) and not overwrite:
            raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")
    else:
        path = os.path.join(PREVIEW_DIR, f"{variant}.jsonl")

    model = _get_openai_model(meta["rewrite_model"], config, meta["job_id"])
    with open(model.state_path, "r", encoding="utf-8") as f:
        custom_ids = json.load(f)["custom_ids"]
    outputs = model.retrieve_batch()
    outputs_by_id = {cid: out[0] for cid, out in zip(custom_ids, outputs)}

    source_records = _load_source(
        plan, {"answers_model": meta["answers_model"]}, meta["limit"]
    )
    metadata = {
        **meta["plan"],
        "rewrite_model": meta["rewrite_model"],
        "batch_id": meta["batch_id"],
    }
    write_jsonl_file(
        path, assemble_records(plan, source_records, outputs_by_id, metadata)
    )
    return path


def main() -> None:
    """Command line interface: preview, submit or retrieve one variant."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["preview", "submit", "retrieve"])
    parser.add_argument("variant", help="Variant ID, e.g. de, en_error, de_error")
    parser.add_argument(
        "--model", default="gpt-4.1", help="OpenAI model used for rewriting"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only rewrite the first N answers"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing answer file"
    )
    parser.add_argument("--config_path", default="config.yml")
    parser.add_argument("--experiment", default="experiment.json")
    args = parser.parse_args()

    config = load_config(args.config_path)
    experiment = load_experiment(args.experiment)

    if args.action == "preview":
        path = preview(args.variant, args.model, args.limit or 3, config, experiment)
        print(f"Preview written to {path}")
    elif args.action == "submit":
        batch_id = submit(args.variant, args.model, args.limit, config, experiment)
        print(
            f"Submitted batch {batch_id}. Run 'retrieve {args.variant}' once it has finished."
        )
    else:
        path = retrieve(args.variant, config, overwrite=args.overwrite)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
