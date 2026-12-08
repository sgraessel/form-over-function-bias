"""
Write the comparisons defined by experiment.json into every judge's tasks file.

* Existing comparisons keep their status; new ones start as NOT_FINISHED.
* ``answers_model`` and ``question_variant`` are copied from experiment.json.
* Meta tasks (meta_tasks.json) are set to FINISHED only if all comparisons of
  their tasks file are COMPLETED, so new comparisons are picked up by SLURM.
* ``--add_judge MODEL`` creates tasks_<model>.json from tasks_template.json
  (fill in its sampling parameters from the model card afterwards).

Run from the repository root:
    python tasks_files/generate_tasks_files.py [--add_judge Qwen/Qwen3-32B]
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, "src")

from utils.tasks.comparisons import build_comparisons, update_comparisons  # noqa: E402
from utils.utils import (
    load_experiment,
    remove_organization_from_hf_model_name,
)  # noqa: E402

TASKS_DIR = "tasks_files"


def write_json(path: str, data: dict) -> None:
    """Write ``data`` as indented JSON."""
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--add_judge", help="Create a tasks file for this judge model")
    args = parser.parse_args()

    experiment = load_experiment()
    pairs = build_comparisons(experiment)

    if args.add_judge:
        path = os.path.join(
            TASKS_DIR,
            f"tasks_{remove_organization_from_hf_model_name(args.add_judge)}.json",
        )
        if os.path.exists(path):
            sys.exit(f"{path} already exists.")
        with open(os.path.join(TASKS_DIR, "tasks_template.json")) as f:
            template = json.load(f)
        write_json(path, {**template, "judge_model_name": args.add_judge})
        print(
            f"Created {path}. Check its sampling parameters; add it to meta_tasks.json for SLURM runs."
        )

    completed = {}
    for path in sorted(glob.glob(os.path.join(TASKS_DIR, "tasks_*.json"))):
        if path.endswith("tasks_template.json"):
            continue
        with open(path) as f:
            tasks = json.load(f)
        tasks["answers_model"] = experiment["answers_model"]
        tasks["question_variant"] = experiment["question_variant"]
        update_comparisons(tasks, pairs)
        write_json(path, tasks)
        completed[path] = all(c["status"] == "COMPLETED" for c in tasks["comparisons"])

    meta_path = os.path.join(TASKS_DIR, "meta_tasks.json")
    with open(meta_path) as f:
        meta = json.load(f)
    for key, info in meta.items():
        if not key.startswith("_") and info["path"] in completed:
            info["status"] = "FINISHED" if completed[info["path"]] else "NOT_FINISHED"
    write_json(meta_path, meta)

    print(f"{len(pairs)} comparisons in {len(completed)} tasks files:")
    for a, b in pairs:
        print(f"  {a} vs {b}")
