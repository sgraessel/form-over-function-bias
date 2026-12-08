"""Logging setup and the per-job run log (CSV) written at the end of main.py."""

import csv
import logging
import os


def setup_logger(logger_name: str, log_level: int) -> logging.Logger:
    """
    Return a logger that writes to the console at ``log_level``.

    Handlers are only added once per logger name, so calling this repeatedly
    does not duplicate output.
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    logger.debug(
        f"Logger '{logger_name}' set up with level {logging.getLevelName(log_level)}"
    )

    return logger


def log_job_info(tasks: dict, config: dict, execution_time: int) -> None:
    """
    Append one row describing this job to ``config["run_info_csv_path"]``.

    Args:
        tasks: The standard tasks file content of the job.
        config: The loaded config.yml.
        execution_time: Job runtime in seconds.
    """
    # TODO: also log resources used, files written, ...
    job_info = {
        "job_id": os.getenv("SLURM_JOB_ID", "local_run"),
        "execution_time": execution_time,
        "base_data_model": tasks["base_data_model"],
        "judge_model": tasks["judge_model_name"],
    }

    csv_file_path = config["run_info_csv_path"]
    file_exists = os.path.isfile(csv_file_path)

    with open(csv_file_path, mode="a", newline="") as csvfile:
        fieldnames = list(job_info.keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(job_info)
