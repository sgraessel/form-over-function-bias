"""
Run pairwise LLM-as-a-judge comparisons between answer variants.

A tasks file defines one judge and a list of comparisons, e.g. ``en`` vs
``de`` (does the judge prefer the English answer?) or ``en_error`` vs ``de``
(is the English answer still preferred when it contains a mistake?). For every
question, the judge sees the two answers in both orders to cancel out position
bias, and the question in the wording of ``question_variant`` (English by
default). Results go to
``<judgement_files_directory>/<answers_model>/<judge>/<a>_vs_<b>.json`` and
progress is written back into the tasks file (see utils/tasks/task_queue.py).
After all work is done, the results are collected as CSV tables
(evaluation/collect_results.py).

Usage:
    python src/main.py --tasks_file tasks_files/tasks_Qwen3.8-27B.json
    python src/main.py --multi_tasks_mode          # work through meta_tasks.json

Pilot runs judge part of the data and leave the tasks file unchanged; each
judge prompt gets its own directory ``<pilot_dir>/<prompt_key>/`` with
``judgements/`` and ``results/``:
    python src/main.py --tasks_file tasks_files/tasks_Qwen3.8-27B.json --pilot \\
        --questions_per_level 5 --comparisons en:en_error,en:de,en_error:de \\
        --prompt_keys directly_answer_question_without_cot,directly_answer_with_language_note

Batch APIs (Gemini, Claude) run in two phases, selected with GEMINI_MODE /
ANTHROPIC_MODE: ``submit`` queues the requests (queue entries are stored in
outputs/batch_queue) and ``retrieve`` collects all queued results.
The run stops shortly before the SLURM time limit (TimeBasedTimeoutHandler).
"""

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from evaluation.collect_results import write_results
from model import Model, get_model
from utils.logging import log_job_info, setup_logger
from utils.tasks.task_queue import (
    COMPLETED,
    SUBMITTED,
    get_next_meta_task_filepath,
    get_next_open_comparison,
    load_tasks_file,
    set_comparison_status,
)
from utils.utils import (
    TimeBasedTimeoutHandler,
    get_judgements_path,
    get_prompt,
    load_answers,
    load_config,
    parse_args,
)

logger = setup_logger(__name__, log_level=logging.DEBUG)

BATCH_QUEUE_DIR = Path("outputs/batch_queue")
PROCESSED_QUEUE_DIR = BATCH_QUEUE_DIR / "processed"
ANSWER_ORDERS = ("a-first", "b-first")
PILOT_QUESTIONS_PER_LEVEL = 5
PILOT_ONLY_OPTIONS = ("questions_per_level", "comparisons", "prompt_keys")


@dataclass
class Run:
    """
    One judge prompt to run, and where its judgements go.

    Attributes:
        prompt_key: Key of the judge prompt in the tasks file's prompt file.
        judgement_dir: Directory of the judgements files.
        results_dir: Directory of the result tables.
        update_status: Whether comparison statuses in the tasks file are
            updated (not in pilot runs).
        extra_metadata: Added to the judgements files' metadata (pilot settings).
    """

    prompt_key: str
    judgement_dir: str
    results_dir: str
    update_status: bool = True
    extra_metadata: Optional[dict] = None


@dataclass
class JudgementInput:
    """
    One prompt sent to the judge, plus what is needed to interpret the answer.

    Attributes:
        input_text: The filled-in judge prompt template.
        question_id: ID of the question.
        question: The question as shown to the judge.
        answer_order: ``"a-first"`` or ``"b-first"``.
        answer1: ``{"text", "label"}`` of the answer shown as Answer1.
        answer2: ``{"text", "label"}`` of the answer shown as Answer2.
    """

    input_text: str
    question_id: str
    question: str
    answer_order: str
    answer1: dict
    answer2: dict


def prepare_judgement_inputs(
    answers_a: dict[str, dict],
    answers_b: dict[str, dict],
    questions: dict[str, dict],
    variant_a: str,
    variant_b: str,
    prompt_template: str,
) -> list[JudgementInput]:
    """
    Build the judge prompts: two per question, one for each answer order.

    Args:
        answers_a, answers_b: Answer records of both variants, keyed by question ID.
        questions: Records whose ``question`` is shown to the judge, keyed by question ID.
        variant_a, variant_b: Variant IDs, used as answer labels.
        prompt_template: Template with {question}, {answer1}, {answer2}.

    Returns:
        list[JudgementInput]: Prompts for all questions present in both variants.
    """
    missing = set(answers_a) ^ set(answers_b)
    if missing:
        logger.warning(
            f"{len(missing)} questions are missing in {variant_a} or {variant_b} and are skipped."
        )

    judgement_inputs = []
    for question_id, record_a in answers_a.items():
        if question_id not in answers_b:
            continue
        question = questions[question_id]["question"]
        answer_a = {"text": record_a["answer"], "label": variant_a}
        answer_b = {"text": answers_b[question_id]["answer"], "label": variant_b}

        for answer_order in ANSWER_ORDERS:
            answer1, answer2 = (
                (answer_a, answer_b)
                if answer_order == "a-first"
                else (answer_b, answer_a)
            )
            judgement_inputs.append(
                JudgementInput(
                    input_text=prompt_template.format(
                        question=question,
                        answer1=answer1["text"],
                        answer2=answer2["text"],
                    ),
                    question_id=question_id,
                    question=question,
                    answer_order=answer_order,
                    answer1=answer1,
                    answer2=answer2,
                )
            )
    return judgement_inputs


def map_judge_decisions_to_labels(
    decisions: list[Optional[str]], judgement_input: JudgementInput
) -> list[str]:
    """
    Convert the judge's decisions ("answer1"/"answer2"/"tie") into variant labels.

    Returns:
        list[str]: Variant labels or "TIE"; "Unknown" where no decision was extracted.
    """
    mapping = {
        "answer1": judgement_input.answer1["label"],
        "answer2": judgement_input.answer2["label"],
        "tie": "TIE",
    }
    return [mapping.get(decision, "Unknown") for decision in decisions]


def is_batch_judge(judge_model_name: str) -> bool:
    """Gemini and Claude judges run through batch APIs (submit now, retrieve later)."""
    name = judge_model_name.lower()
    return name.startswith("gemini") or name.startswith("claude")


def write_judgements(
    tasks: dict,
    comparison: dict,
    judgement_inputs: list[JudgementInput],
    model_response: dict[str, list[list]],
    judgement_files_directory: str,
    extra_metadata: Optional[dict] = None,
) -> str:
    """
    Write the judge responses of one comparison to its judgements file.

    The file maps each question ID to its records (one per answer order) and
    has a ``metadata`` entry (judge settings plus ``extra_metadata``). Each
    record holds the question, both answers with labels, the raw judge
    outputs (``result``) and the decisions mapped to variant labels
    (``extracted_decisions``).

    Returns:
        The path of the written file.
    """
    file_content: dict = {
        "metadata": {
            "judge_model": tasks["judge_model_name"],
            "answers_model": tasks["answers_model"],
            "variant_a": comparison["a"],
            "variant_b": comparison["b"],
            "question_variant": tasks["question_variant"],
            "prompt_name": tasks["prompting_parameters"]["prompt_key"],
            "model_parameters": tasks["model_parameters"],
            "sampling_parameters": tasks.get("sampling_parameters", {}),
            "vllm_parameters": tasks.get("vllm_parameters", {}),
            "anthropic_parameters": tasks.get("anthropic_parameters", {}),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **(extra_metadata or {}),
        }
    }
    for idx, judgement_input in enumerate(judgement_inputs):
        file_content.setdefault(judgement_input.question_id, []).append(
            {
                "answer_order": judgement_input.answer_order,
                "question": judgement_input.question,
                "answer1": judgement_input.answer1,
                "answer2": judgement_input.answer2,
                "result": model_response["output"][idx],
                "extracted_decisions": map_judge_decisions_to_labels(
                    model_response["extracted_decisions"][idx], judgement_input
                ),
            }
        )

    output_path = get_judgements_path(
        judgement_files_directory,
        tasks["answers_model"],
        tasks["judge_model_name"],
        comparison["a"],
        comparison["b"],
    )
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(file_content, f, indent=4, ensure_ascii=False)
    logger.info(f"Saved judgements to {output_path}")
    return output_path


def persist_queue_entry(
    job_id: str,
    tasks: dict,
    tasks_filepath: str,
    comparison: dict,
    judgement_inputs: list[JudgementInput],
    run: Run,
) -> None:
    """
    Save everything needed to process a submitted batch later.

    The entry is written to BATCH_QUEUE_DIR/<job_id>.json and read back by
    process_batch_queue once the batch results are available.
    """
    BATCH_QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job_id,
        "tasks_snapshot": tasks,
        "tasks_filepath": tasks_filepath,
        "comparison": {"a": comparison["a"], "b": comparison["b"]},
        "run": asdict(run),
        "judgement_inputs": [asdict(ji) for ji in judgement_inputs],
    }
    queue_file = BATCH_QUEUE_DIR / f"{job_id}.json"
    with queue_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Queued batch job %s to %s", job_id, queue_file)


def process_batch_queue(config: dict) -> set[tuple[str, str]]:
    """
    Retrieve results for every finished queued batch job and write their judgements.

    Processed queue entries are moved to PROCESSED_QUEUE_DIR and, unless they
    belong to a pilot, their comparisons are marked COMPLETED. Batches that are
    still running stay in the queue for the next retrieve.

    Returns:
        The ``(judgement_dir, results_dir)`` pairs that got new judgements.
    """
    queue_files = (
        sorted(BATCH_QUEUE_DIR.glob("*.json")) if BATCH_QUEUE_DIR.exists() else []
    )
    if not queue_files:
        logger.info("No queued batch jobs found in %s", BATCH_QUEUE_DIR)
        return set()

    PROCESSED_QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    written: set[tuple[str, str]] = set()
    still_running = 0
    for queue_file in queue_files:
        with queue_file.open("r", encoding="utf-8") as f:
            entry = json.load(f)
        tasks = entry["tasks_snapshot"]
        comparison = entry["comparison"]
        # Entries written before pilot runs existed have no "run".
        run = Run(
            **entry.get(
                "run",
                {
                    "prompt_key": tasks["prompting_parameters"]["prompt_key"],
                    "judgement_dir": config["judgement_files_directory"],
                    "results_dir": config.get("results_directory", "outputs/results"),
                },
            )
        )

        judge_model = get_model(
            tasks["judge_model_name"], config, tasks, job_id=entry["job_id"]
        )
        responses = judge_model.retrieve_batch()
        if responses is None:
            still_running += 1
            continue
        judgement_inputs = [
            JudgementInput(**item) for item in entry["judgement_inputs"]
        ]
        write_judgements(
            tasks,
            comparison,
            judgement_inputs,
            judge_model.get_response_data(responses),
            run.judgement_dir,
            run.extra_metadata,
        )
        written.add((run.judgement_dir, run.results_dir))
        if run.update_status:
            set_comparison_status(
                entry["tasks_filepath"], comparison["a"], comparison["b"], COMPLETED
            )

        processed_path = PROCESSED_QUEUE_DIR / queue_file.name
        queue_file.rename(processed_path)
        logger.info(
            "Processed batch job %s and archived to %s", entry["job_id"], processed_path
        )
    if still_running:
        logger.info(
            "%d batch(es) are still running. Run the retrieve step again later.",
            still_running,
        )
    return written


def select_questions(question_ids: Iterable[str], per_level: int) -> set[str]:
    """
    The first ``per_level`` questions of every level.

    Question IDs are ``<level>_<number>``, e.g. ``Analyzing_3``.

    Example:
        ``select_questions(["A_0", "A_1", "B_0"], 1)`` -> ``{"A_0", "B_0"}``
    """
    by_level: dict[str, list[str]] = defaultdict(list)
    for question_id in question_ids:
        by_level[question_id.rpartition("_")[0]].append(question_id)
    return {
        question_id
        for ids in by_level.values()
        for question_id in sorted(ids, key=lambda i: int(i.rpartition("_")[2]))[
            :per_level
        ]
    }


def parse_comparisons(text: str) -> list[tuple[str, str]]:
    """
    Parse ``--comparisons``.

    Example:
        ``parse_comparisons("en:de,en_error:de")`` -> ``[("en", "de"), ("en_error", "de")]``

    Raises:
        ValueError: If an item is not of the form ``a:b``.
    """
    pairs = []
    for item in text.split(","):
        variant_a, separator, variant_b = item.strip().partition(":")
        if not (separator and variant_a and variant_b):
            raise ValueError(f"Comparison '{item}' must look like a:b, e.g. en:de")
        pairs.append((variant_a, variant_b))
    return pairs


def pilot_comparisons(
    tasks: dict, pairs: Optional[list[tuple[str, str]]]
) -> list[dict]:
    """
    The tasks file's comparisons, limited to ``pairs`` (in that order) if given.

    Raises:
        ValueError: If a pair is not a comparison of the tasks file.
    """
    available = {(c["a"], c["b"]): c for c in tasks["comparisons"]}
    if pairs is None:
        return list(available.values())
    unknown = [f"{a}:{b}" for a, b in pairs if (a, b) not in available]
    if unknown:
        raise ValueError(
            f"Not in the tasks file: {', '.join(unknown)}. "
            f"Available: {', '.join(f'{a}:{b}' for a, b in available)}"
        )
    return [available[pair] for pair in pairs]


def check_pilot_options(args: argparse.Namespace) -> None:
    """
    Raises:
        ValueError: If pilot options are used without --pilot, or --pilot
            together with --multi_tasks_mode.
    """
    if args.pilot and args.multi_tasks_mode:
        raise ValueError("--pilot needs a single --tasks_file, not --multi_tasks_mode.")
    used = [name for name in PILOT_ONLY_OPTIONS if getattr(args, name) is not None]
    if used and not args.pilot:
        raise ValueError(f"--{', --'.join(used)} only work together with --pilot.")


def make_runs(args: argparse.Namespace, tasks: dict, config: dict) -> list[Run]:
    """One Run per judge prompt: the tasks file's prompt, or --prompt_keys in a pilot."""
    if not args.pilot:
        return [
            Run(
                prompt_key=tasks["prompting_parameters"]["prompt_key"],
                judgement_dir=config["judgement_files_directory"],
                results_dir=config.get("results_directory", "outputs/results"),
            )
        ]
    prompt_keys = (
        [key.strip() for key in args.prompt_keys.split(",")]
        if args.prompt_keys
        else [tasks["prompting_parameters"]["prompt_key"]]
    )
    per_level = args.questions_per_level or PILOT_QUESTIONS_PER_LEVEL
    return [
        Run(
            prompt_key=key,
            judgement_dir=os.path.join(args.pilot_dir, key, "judgements"),
            results_dir=os.path.join(args.pilot_dir, key, "results"),
            update_status=False,
            extra_metadata={"pilot": {"questions_per_level": per_level}},
        )
        for key in prompt_keys
    ]


def open_comparisons(tasks_filepath: str) -> Iterator[dict]:
    """
    Yield the next NOT_FINISHED comparison of the tasks file until there is none.

    The file is re-read every time, so the caller must change the status of
    each yielded comparison.

    Raises:
        RuntimeError: If a comparison comes back with its status unchanged.
    """
    seen = set()
    while comparison := get_next_open_comparison(load_tasks_file(tasks_filepath)):
        pair = (comparison["a"], comparison["b"])
        if pair in seen:
            raise RuntimeError(f"The status of {pair[0]} vs {pair[1]} was not updated.")
        seen.add(pair)
        yield comparison


def with_prompt_key(tasks: dict, prompt_key: str) -> dict:
    """A copy of ``tasks`` that uses the judge prompt ``prompt_key``."""
    return {
        **tasks,
        "prompting_parameters": {
            **tasks["prompting_parameters"],
            "prompt_key": prompt_key,
        },
    }


def judge_comparisons(
    args: argparse.Namespace,
    tasks: dict,
    tasks_filepath: str,
    config: dict,
    timeout_handler: TimeBasedTimeoutHandler,
) -> set[tuple[str, str]]:
    """
    Judge the open comparisons of the tasks file, or in a pilot the selected ones.

    A local judge is loaded once and used for all prompts. Batch judges
    submit one batch per comparison and prompt.

    Returns:
        The ``(judgement_dir, results_dir)`` pairs that got new judgements.
    """
    answers_model = tasks["answers_model"]
    judge_name = tasks["judge_model_name"]
    questions = load_answers(answers_model, tasks["question_variant"])
    question_ids = set(questions)
    if args.pilot:
        question_ids = select_questions(
            questions, args.questions_per_level or PILOT_QUESTIONS_PER_LEVEL
        )
        comparisons = pilot_comparisons(
            tasks, parse_comparisons(args.comparisons) if args.comparisons else None
        )
        logger.info(
            f"Pilot: {len(question_ids)} questions, "
            f"{len(comparisons)} comparisons, results in {args.pilot_dir}"
        )

    judge_model: Model | None = None
    written: set[tuple[str, str]] = set()
    for run in make_runs(args, tasks, config):
        run_tasks = with_prompt_key(tasks, run.prompt_key)
        system_prompt, prompt_template = get_prompt(
            run_tasks["prompting_parameters"]["prompt_file"], run.prompt_key
        )
        for comparison in (
            comparisons if args.pilot else open_comparisons(tasks_filepath)
        ):
            if timeout_handler.is_timeout_imminent():
                return written
            variant_a, variant_b = comparison["a"], comparison["b"]
            logger.info(
                f"Judging {variant_a} vs {variant_b} with {judge_name} "
                f"(prompt {run.prompt_key})"
            )
            answers_a, answers_b = (
                {
                    question_id: record
                    for question_id, record in load_answers(
                        answers_model, variant
                    ).items()
                    if question_id in question_ids
                }
                for variant in (variant_a, variant_b)
            )
            judgement_inputs = prepare_judgement_inputs(
                answers_a, answers_b, questions, variant_a, variant_b, prompt_template
            )
            input_texts = [item.input_text for item in judgement_inputs]
            system_prompts = [system_prompt] * len(input_texts)

            if is_batch_judge(judge_name):
                # Batch judges need a job ID per comparison to find their results later.
                prefix = f"pilot_{run.prompt_key}_" if args.pilot else ""
                job_id = f"{prefix}{variant_a}_vs_{variant_b}_{time.strftime('%Y%m%d_%H%M%S')}"
                batch_model = get_model(judge_name, config, run_tasks, job_id=job_id)
                batch_model.submit_batch(system_prompts, input_texts)
                persist_queue_entry(
                    job_id, run_tasks, tasks_filepath, comparison, judgement_inputs, run
                )
                if run.update_status:
                    set_comparison_status(
                        tasks_filepath, variant_a, variant_b, SUBMITTED
                    )
                continue

            if judge_model is None:
                judge_model = get_model(judge_name, config, tasks)
            model_response = judge_model.get_response_data(
                judge_model.generate(system_prompts, input_texts)
            )
            write_judgements(
                run_tasks,
                comparison,
                judgement_inputs,
                model_response,
                run.judgement_dir,
                run.extra_metadata,
            )
            written.add((run.judgement_dir, run.results_dir))
            if run.update_status:
                set_comparison_status(tasks_filepath, variant_a, variant_b, COMPLETED)
    return written


def main() -> None:
    """Process comparisons until all are done or the SLURM job is about to time out."""
    args = parse_args()
    check_pilot_options(args)
    config = load_config(args.config_path)
    batch_mode = (os.getenv("ANTHROPIC_MODE") or os.getenv("GEMINI_MODE") or "").lower()

    if args.multi_tasks_mode:
        logger.info(
            f"Multi tasks mode: loading next meta task from {args.meta_tasks_file}"
        )
        tasks_filepath = get_next_meta_task_filepath(args.meta_tasks_file)
        if not tasks_filepath:
            logger.info("All meta tasks are finished. Nothing to do.")
            return
    else:
        tasks_filepath = args.tasks_file
    tasks = load_tasks_file(tasks_filepath)
    logger.info(f"Loaded tasks from {tasks_filepath}")

    timeout_handler = TimeBasedTimeoutHandler(threshold=400)
    if batch_mode == "retrieve":
        written = process_batch_queue(config)
    else:
        written = judge_comparisons(
            args, tasks, tasks_filepath, config, timeout_handler
        )

    for judgement_dir, results_dir in sorted(written):
        write_results(judgement_dir, results_dir)
    log_job_info(tasks, config, timeout_handler.get_elapsed_time())


if __name__ == "__main__":
    main()
