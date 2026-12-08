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
After all work is done, metrics are summarised in an Excel overview.

Usage:
    python src/main.py --tasks_file tasks_files/tasks_phi-4.json
    python src/main.py --multi_tasks_mode          # work through meta_tasks.json

Batch APIs (Gemini, Claude) run in two phases, selected with GEMINI_MODE /
ANTHROPIC_MODE: ``submit`` queues the requests (queue entries are stored in
outputs/batch_queue) and ``retrieve`` collects all queued results.
The run stops shortly before the SLURM time limit (TimeBasedTimeoutHandler).
"""

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from evaluation.create_overview_xlsx import create_excel_overview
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
) -> str:
    """
    Write the judge responses of one comparison to its judgements file.

    The file maps each question ID to its records (one per answer order) and
    has a ``metadata`` entry. Each record holds the question, both answers
    with labels, the raw judge outputs (``result``) and the decisions mapped
    to variant labels (``extracted_decisions``).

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
            "sampling_parameters": tasks["sampling_parameters"],
            "vllm_parameters": tasks.get("vllm_parameters", {}),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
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
        "judgement_inputs": [asdict(ji) for ji in judgement_inputs],
    }
    queue_file = BATCH_QUEUE_DIR / f"{job_id}.json"
    with queue_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("Queued batch job %s to %s", job_id, queue_file)


def process_batch_queue(config: dict) -> bool:
    """
    Retrieve results for every queued batch job and write their judgements.

    Processed queue entries are moved to PROCESSED_QUEUE_DIR and their
    comparisons are marked COMPLETED. Raises if a batch is not finished yet.

    Returns:
        bool: True if at least one judgements file was written.
    """
    queue_files = (
        sorted(BATCH_QUEUE_DIR.glob("*.json")) if BATCH_QUEUE_DIR.exists() else []
    )
    if not queue_files:
        logger.info("No queued batch jobs found in %s", BATCH_QUEUE_DIR)
        return False

    PROCESSED_QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    for queue_file in queue_files:
        with queue_file.open("r", encoding="utf-8") as f:
            entry = json.load(f)
        tasks = entry["tasks_snapshot"]
        comparison = entry["comparison"]

        judge_model = get_model(
            tasks["judge_model_name"], config, tasks, job_id=entry["job_id"]
        )
        model_response = judge_model.get_response_data(judge_model.retrieve_batch())
        judgement_inputs = [
            JudgementInput(**item) for item in entry["judgement_inputs"]
        ]

        write_judgements(
            tasks,
            comparison,
            judgement_inputs,
            model_response,
            config["judgement_files_directory"],
        )
        set_comparison_status(
            entry["tasks_filepath"], comparison["a"], comparison["b"], COMPLETED
        )

        processed_path = PROCESSED_QUEUE_DIR / queue_file.name
        queue_file.rename(processed_path)
        logger.info(
            "Processed batch job %s and archived to %s", entry["job_id"], processed_path
        )
    return True


def main() -> None:
    """Process comparisons until all are done or the SLURM job is about to time out."""
    args = parse_args()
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

    judgement_files_directory = config["judgement_files_directory"]
    timeout_handler = TimeBasedTimeoutHandler(threshold=400)
    produced_outputs = False

    if batch_mode == "retrieve":
        produced_outputs = process_batch_queue(config)
    else:
        system_prompt, prompt_template = get_prompt(
            tasks["prompting_parameters"]["prompt_file"],
            tasks["prompting_parameters"]["prompt_key"],
        )
        answers_model = tasks["answers_model"]
        questions = load_answers(answers_model, tasks["question_variant"])
        judge_name = tasks["judge_model_name"]
        judge_model: Model | None = None

        while not timeout_handler.is_timeout_imminent():
            comparison = get_next_open_comparison(tasks)
            if comparison is None:
                logger.info("All comparisons are finished or submitted.")
                break
            variant_a, variant_b = comparison["a"], comparison["b"]
            logger.info(f"Judging {variant_a} vs {variant_b} with {judge_name}")

            judgement_inputs = prepare_judgement_inputs(
                load_answers(answers_model, variant_a),
                load_answers(answers_model, variant_b),
                questions,
                variant_a,
                variant_b,
                prompt_template,
            )
            input_texts = [item.input_text for item in judgement_inputs]
            system_prompts = [system_prompt] * len(input_texts)

            if is_batch_judge(judge_name):
                # Batch judges need a job ID per comparison to find their results later.
                job_id = f"{variant_a}_vs_{variant_b}_{time.strftime('%Y%m%d_%H%M%S')}"
                judge_model = get_model(judge_name, config, tasks, job_id=job_id)
                if getattr(judge_model, "mode", "") == "submit":
                    persist_queue_entry(
                        job_id, tasks, tasks_filepath, comparison, judgement_inputs
                    )
                    judge_model.submit_batch(system_prompts, input_texts)
                    tasks = set_comparison_status(
                        tasks_filepath, variant_a, variant_b, SUBMITTED
                    )
                    continue
            elif judge_model is None:
                # Local (vLLM) and synchronous judges are loaded once per run.
                judge_model = get_model(judge_name, config, tasks)

            model_response = judge_model.get_response_data(
                judge_model.generate(system_prompts, input_texts)
            )
            write_judgements(
                tasks,
                comparison,
                judgement_inputs,
                model_response,
                judgement_files_directory,
            )
            produced_outputs = True
            tasks = set_comparison_status(
                tasks_filepath, variant_a, variant_b, COMPLETED
            )

    if produced_outputs:
        create_excel_overview(
            judgement_files_directory=judgement_files_directory,
            excel_output_directory=config["excel_output_directory"],
        )
    log_job_info(tasks, config, timeout_handler.get_elapsed_time())


if __name__ == "__main__":
    main()
