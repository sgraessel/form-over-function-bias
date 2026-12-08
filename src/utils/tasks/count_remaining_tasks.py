"""
Print how many (task, variant) judge runs are done across all meta tasks.

Usage:
    python src/utils/tasks/count_remaining_tasks.py [--meta_tasks_file PATH]
"""

import json
import os

from utils.tasks.task_queue import load_tasks_file
from utils.utils import parse_args

if __name__ == "__main__":
    args = parse_args()
    meta_tasks = load_tasks_file(args.meta_tasks_file)

    tbd = 0
    done = 0
    for meta_task_id, meta_task_info in meta_tasks.items():
        if meta_task_id.startswith("_"):
            continue  # skip comments

        standard_tasks_filepath = meta_task_info["path"]
        if not os.path.exists(standard_tasks_filepath):
            print(
                f"Standard tasks file does not exist: {standard_tasks_filepath}. Skipping."
            )
            continue

        with open(standard_tasks_filepath, "r") as f:
            standard_tasks = json.load(f)

        for task in standard_tasks["tasks"]:
            done += len(task["done"])
            tbd += len(standard_tasks["base_data_variants"]) - len(task["done"])

    total = done + tbd
    percentage = (done / total) * 100 if total else 100.0
    print(f"Tasks done: {done}/{total} ({percentage:.2f}%)")
