"""Shared helpers: CLI arguments, config/prompt loading, answer files and paths."""

import argparse
import json
import os
import time
from logging import DEBUG
from typing import Any

import yaml

from utils.logging import setup_logger

logger = setup_logger(__file__, DEBUG)

ANSWERS_DIR = "data/answers"
EXPERIMENT_FILE = "experiment.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line arguments of main.py and the task helper scripts."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_path",
        type=str,
        default="config.yml",
        help="Path to the configuration YAML file.",
    )
    parser.add_argument(
        "--tasks_file",
        type=str,
        default="tasks.json",
        help="Path to the tasks JSON file of one judge.",
    )
    parser.add_argument(
        "--multi_tasks_mode",
        action="store_true",
        help="Work through the tasks files listed in --meta_tasks_file.",
    )
    parser.add_argument(
        "--meta_tasks_file",
        type=str,
        default="tasks_files/meta_tasks.json",
        help="Path to the meta tasks JSON file.",
    )
    pilot = parser.add_argument_group(
        "pilot runs",
        "A small experiment on part of the data. Results go to --pilot_dir; "
        "the statuses in the tasks file are not changed.",
    )
    pilot.add_argument("--pilot", action="store_true", help="Run a pilot.")
    pilot.add_argument(
        "--questions_per_level",
        type=int,
        help="Judge the first N questions of every level (default 5).",
    )
    pilot.add_argument(
        "--comparisons",
        type=str,
        help="Only these comparisons of the tasks file, e.g. en:en_error,en:de,en_error:de "
        "(default: all).",
    )
    pilot.add_argument(
        "--prompt_keys",
        type=str,
        help="Judge prompts to run, comma-separated (default: the tasks file's prompt_key).",
    )
    pilot.add_argument(
        "--pilot_dir",
        type=str,
        default="outputs/pilot",
        help="Output directory of pilot runs (default outputs/pilot).",
    )
    return parser.parse_args(argv)


def load_config(path: str) -> dict:
    """Load the YAML config (API keys, output directories, ...); see config.yml.example."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def config_value(config: dict, key: str, env: str | None = None) -> str | None:
    """
    A config.yml value, or else the environment variable ``env``.

    Placeholders from config.yml.example such as ``<your_token_here>`` count as unset.
    """
    value = config.get(key) or (os.getenv(env) if env else None)
    if isinstance(value, str) and value.startswith("<"):
        return None
    return value


def load_experiment(path: str = EXPERIMENT_FILE) -> dict:
    """Load experiment.json (answer variants and which pairs to judge)."""
    with open(path, "r") as f:
        return json.load(f)


def get_prompt(prompt_file: str, prompt_key: str) -> tuple[str, str]:
    """
    Load a judge prompt from a prompts JSON file (e.g. data/chen-et-al/prompts.json).

    Returns:
        ``(system_prompt, template)``; the template has ``{question}``,
        ``{answer1}`` and ``{answer2}`` placeholders.
    """
    with open(prompt_file, "r") as f:
        prompts = json.load(f)
    return prompts[prompt_key]["system"], prompts[prompt_key]["template"]


def get_answers_path(answers_model: str, variant: str) -> str:
    """
    Path of an answer variant file.

    Example:
        ``get_answers_path("gpt-4.1", "de")`` -> ``data/answers/gpt-4.1/de.jsonl``
    """
    return os.path.join(ANSWERS_DIR, answers_model, f"{variant}.jsonl")


def load_answers(answers_model: str, variant: str) -> dict[str, dict]:
    """
    Load an answer variant file, keyed by ``question_id``.

    Each record has ``question_id``, ``question``, ``answer``, ``answer_id``
    and ``metadata``.
    """
    records = read_jsonl_file(get_answers_path(answers_model, variant))
    return {record["question_id"]: record for record in records}


def read_jsonl_file(file_path: str) -> list[dict]:
    """Read a JSON Lines file into a list of dicts."""
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl_file(file_path: str, data: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a JSON Lines file, overwriting it."""
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def get_judgements_path(
    base_path: str,
    answers_model: str,
    judge_model: str,
    variant_a: str,
    variant_b: str,
) -> str:
    """
    Return the judgements file of one comparison; its directory is created.

    Layout: ``<base_path>/<answers_model>/<judge_model>/<variant_a>_vs_<variant_b>.json``,
    with any Hugging Face organisation prefix removed from the judge name.
    """
    directory = os.path.join(
        base_path, answers_model, remove_organization_from_hf_model_name(judge_model)
    )
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, f"{variant_a}_vs_{variant_b}.json")


def remove_organization_from_hf_model_name(model_name: str) -> str:
    """
    Remove the organization from a (Hugging Face) model name.

    Example:
        ``"meta-llama/Llama-3.3-70B-Instruct"`` -> ``"Llama-3.3-70B-Instruct"``
    """
    return model_name.split("/")[-1]


class TimeBasedTimeoutHandler:
    """
    A handler to gracefully shut down the script when the remaining time is below a certain threshold.
    This is useful to ensure that the script can finish processing/saving before the job is terminated.
    """

    def __init__(self, threshold: int = 300):
        """
        Read the job start and end time from SLURM (or assume a 30 minute job).

        Args:
            threshold (int): The threshold in seconds to consider the timeout imminent. Default is 300 seconds (5 minutes).
        """

        logger.info("Initializing TimeBasedTimeoutHandler.")

        job_start_time = os.getenv("SLURM_JOB_START_TIME")
        if job_start_time is None:
            logger.warning("SLURM_JOB_START_TIME environment variable not set. ")
            job_start_time = int(time.time())
        else:
            job_start_time = int(job_start_time)

        job_end_time = os.getenv("SLURM_JOB_END_TIME")
        if job_end_time is None:
            logger.warning(
                "SLURM_JOB_END_TIME environment variable not set. "
                "Timeout handling may not work as expected."
            )
            job_end_time = int(time.time()) + 1800  # Default to 30 minutes from now
        else:
            job_end_time = int(job_end_time)
        logger.info(f"Job end time from SLURM: {time.ctime(job_end_time)}")

        self.start_time = job_start_time
        self.end_time = job_end_time
        self.threshold = threshold

    def is_timeout_imminent(self) -> bool:
        """
        Check if the timeout is imminent based on the remaining time.

        Returns:
            bool: True if the timeout is imminent, False otherwise.
        """
        current_time = int(time.time())
        remaining_time = self.end_time - current_time
        logger.info(f"Remaining time: {remaining_time} seconds")
        timeout_imminent = remaining_time <= self.threshold
        if timeout_imminent:
            logger.warning(
                f"Timeout imminent! Only {remaining_time} seconds remaining."
            )
        return timeout_imminent

    def get_elapsed_time(self) -> int:
        """
        Get the elapsed time since the start of the job.

        Returns:
            int: The elapsed time in seconds.
        """
        current_time = int(time.time())
        elapsed_time = current_time - self.start_time
        return elapsed_time
