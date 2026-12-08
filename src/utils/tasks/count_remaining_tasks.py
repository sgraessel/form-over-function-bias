"""
Print how many comparisons are completed, per judge and in total.

Usage:
    python src/utils/tasks/count_remaining_tasks.py [--meta_tasks_file PATH]

Covers the tasks files listed in the meta tasks file plus every other
tasks_files/tasks_*.json (e.g. the API judges).
"""

import glob
from collections import Counter

from utils.tasks.task_queue import load_tasks_file
from utils.utils import parse_args

if __name__ == "__main__":
    args = parse_args()
    meta_tasks = load_tasks_file(args.meta_tasks_file)
    paths = [
        info["path"] for key, info in meta_tasks.items() if not key.startswith("_")
    ]
    paths += [
        p
        for p in sorted(glob.glob("tasks_files/tasks_*.json"))
        if p not in paths and not p.endswith("tasks_template.json")
    ]

    total = Counter()
    for path in paths:
        tasks = load_tasks_file(path)
        counts = Counter(c["status"] for c in tasks["comparisons"])
        total.update(counts)
        print(f"{tasks['judge_model_name']:<50} {dict(counts)}")

    n = sum(total.values())
    done = total["COMPLETED"]
    print(
        f"\nCompleted: {done}/{n} ({(done / n * 100) if n else 100:.1f}%), {dict(total)}"
    )
