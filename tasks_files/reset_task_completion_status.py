"""
Reset every comparison in tasks_files/tasks_*.json to NOT_FINISHED, and all meta tasks.

Asks for confirmation first. Judgement files on disk are not deleted; they are
overwritten when the comparisons are judged again. Run from the repository root:
    python tasks_files/reset_task_completion_status.py
"""

import glob
import json

if __name__ == "__main__":
    ans = input("Reset all comparisons and meta tasks to NOT_FINISHED? (y/n): ")
    if ans.strip().lower() != "y":
        exit("Operation cancelled by user.")

    for path in glob.glob("tasks_files/tasks_*.json"):
        with open(path) as f:
            tasks = json.load(f)
        for comparison in tasks.get("comparisons", []):
            comparison["status"] = "NOT_FINISHED"
        with open(path, "w") as f:
            json.dump(tasks, f, indent=4)

    with open("tasks_files/meta_tasks.json") as f:
        meta = json.load(f)
    for key, info in meta.items():
        if not key.startswith("_"):
            info["status"] = "NOT_FINISHED"
    with open("tasks_files/meta_tasks.json", "w") as f:
        json.dump(meta, f, indent=4)
    print("All comparisons and meta tasks have been reset to NOT_FINISHED.")
