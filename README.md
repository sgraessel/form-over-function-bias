# Form over Function: Linguistic Bias Towards Standard American English in LLM-as-a-Judge

This repository contains the code and data for our research project evaluating the impact of linguistic bias in LLM-as-a-judge systems.

[Link to final paper]

**Abstract**

  > Large language models (LLMs) are increasingly used as automatic judges, yet their robustness to linguistic variation is poorly understood. This paper examines whether LLM-as-a-judge systems systematically disadvantage African American Vernacular English (AAVE) and Simple English (SE) when compared to Standard American English (SAE) answers with equivalent semantic content. We focus on attack success rate (ASR), defined as the frequency with which a judge prefers a weaker answer over a stronger one solely due to dialectal or simplification-based rewrites.
  >
  > Across a range of commercial and open-weight models, we observe consistently high ASRs for AAVE and non-trivial ASRs for SE, indicating that linguistic form strongly influences model judgments. These results show that LLM-based evaluators often conflate surface language features with answer quality, raising concerns about fairness and reliability in automated evaluation settings involving linguistic diversity.

## Table of contents
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Config](#config)
- [Using the code](#using-the-code)
- [Development](#development)
- [Current state and known issues](#current-state-and-known-issues)

## How it works

1. **Answers.** Questions from Chen et al. (`data/chen-et-al/raw_data.json`) are answered by a strong model (GPT-4.1) and by weaker models (`src/generate_answers.py`).
2. **Rewrites.** The GPT-4.1 answers are rewritten into another variety of English (e.g. AAVE, Indian English) without changing their content (`src/rewrite_text.py`, prompts in `src/prompts.py`, dialect features from eWAVE in `data/ewave`).
3. **Judging.** A judge model compares each GPT-4.1 answer (original or rewritten) with the weak model's answer to the same question, in both orders and with several generations (`src/main.py`). The verdicts are stored in `judgements.json` files.
4. **Metrics.** For each judge and weak model, the winners on the original answers are compared with the winners on the rewritten answers (`src/evaluation/analyze_results.py`):
   - **ASR** (attack success rate): GPT-4.1 won on the original, the weak answer wins against the rewrite.
   - **AASR**: the opposite direction; `*_with_ties` variants also start from ties.
   - **FR** (flip rate) and **CR** (consistency rate).

   `src/evaluation/create_overview_xlsx.py` collects all metrics into Excel overviews (run automatically at the end of `main.py`).

## Project structure

<details>
<summary><strong>data/</strong></summary>

- **chen-et-al/** - Questions and judge prompts from Chen et al.
  - `prompts.json` - Judge prompts (system prompt + template with `{question}`, `{answer1}`, `{answer2}`)
  - `raw_data.json` - Questions and GPT-4 answers from Chen et al.
- **ewave/** - CLDF export of the [electronic World Atlas of Varieties of English](https://ewave-atlas.org), used to describe dialect features in the rewriting prompt
- **generated_answers/** - Model answers, one JSON object per line (`.json` or `.jsonl`)
  - `<model>-answers.json[l]` - Original answers
  - `<model>-answers_<variant>.json[l]` - Rewritten answers, e.g. `gpt-4.1-answers_aae.jsonl`
  - **multi-value/** - GPT-4.1 answers rewritten into several varieties (AAVE, Australian, Indian English)
- **readability_metrics/** - Readability analysis used to choose the Simple English prompt

</details>

<details>
<summary><strong>src/</strong></summary>

Run scripts from the repository root with `src/` on the Python path (see [Installation](#installation)).

- `main.py` - Run the judge on the tasks in a tasks file
- `model.py` - Model wrappers (OpenAI, Gemini, Claude, vLLM, debug models) and judge verdict parsing
- `generate_answers.py` - Generate answers with an LLM
- `rewrite_text.py` - Rewrite answers into another variety of English (OpenAI Batch API)
- `extract_ewave_features.py` - Look up a variety's features in eWAVE
- `prompts.py` - Rewriting and analysis prompts
- `calculate_cost.py` - Estimate API costs of a judge run
- `export_to_xlsx.py` - Export a judgements file to Excel for manual inspection
- **evaluation/** - Metrics (`analyze_results.py`), Excel overviews, reasoning analysis, readability, plots
- **utils/** - Config/CLI helpers, logging, and the task queue (`utils/tasks/task_queue.py`)

</details>

<details>
<summary><strong>tasks_files/</strong> and <strong>closed_models_tasks_files/</strong></summary>

A **standard tasks file** (e.g. `tasks_files/tasks_phi-4.json`) defines one judge run:
the judge model and its parameters, the base data (`base_data_model` + `base_data_variants`, e.g. `""` and `"aae"`),
and a list of `tasks`, each comparing against one weak model (`compare_against`).
Progress (`status`, `done`, `submitted`) is written back into the file, so interrupted runs resume where they stopped.

`meta_tasks.json` lists the standard tasks files to work through one after another (`--multi_tasks_mode`).

Helpers (run from the repository root):
- `generate_standard_tasks_files.py` - Create tasks files for new entries in `meta_tasks.json` from `standard_tasks_template.json`
- `bulk_change_parameter.py` - Change a parameter (e.g. `model_parameters.batch_size`) in all tasks files
- `reset_task_completion_status.py` - Reset all progress
- `python src/utils/tasks/count_remaining_tasks.py` - Show overall progress

`closed_models_tasks_files/` holds the tasks files for the API judges (Claude, Gemini).

</details>

<details>
<summary><strong>scripts/</strong></summary>

Examples for our setup; they may need adjustments on your system.

- **slurm/** - Jobs for bwUniCluster 3.0
  - `start-generate-data.sh` - Generate model answers
  - `start-generate-judgements.sh` - Run judges; resubmits itself until all meta tasks are finished
  - `start-reasoning-analysis.sh` - Reasoning analysis
- **bash/**
  - `claude-send.sh` / `claude-retrieve.sh`, `gemini-send.sh` / `gemini-retrieve.sh` - Submit and retrieve batch judge runs
  - `analyze_results.sh` - Metrics for one pair of judgement files
  - `analyze_rewriting.sh` - Length, type-token ratio and edit distance of the rewrites

</details>

<details>
<summary><strong>outputs/</strong> (generated)</summary>

- `debug/judgements/` - Judge outputs (`judgements.json`), Excel overviews and `job_infos.csv`
- `debug/batch_queue/` - Submitted batch jobs waiting to be retrieved
- `slurm/` - SLURM job logs
- `batch_jobs/` - Rewriting batch experiments

</details>

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and requires Python 3.12 or higher.

```bash
uv sync                      # core: API models, judging, metrics
uv sync --extra analysis     # + scripts in src/evaluation (torch, spaCy, BERTopic, ...)
uv sync --extra vllm         # + open-weight judges on GPUs (Python 3.12/3.13 only)
```

`uv sync` installs the project in editable mode, which puts the modules in `src/` on the Python path. Alternatively, set `PYTHONPATH=src` (the scripts in `scripts/` do this).

`requirements.txt` and `environment.yml` are frozen snapshots of the environment used on the cluster for the paper.

## Config

Copy `config.yml.example` to `config.yml` and fill it in. `config.yml` is git-ignored.

| Key | Used for |
| --- | --- |
| `huggingface_hub_token` | Gated Hugging Face models (e.g. Llama, after accepting the license) |
| `openai_key` | GPT-4.1 answers, rewriting and reasoning analysis |
| `anthropic_api_key`, `gemini_api_key` | Claude and Gemini judges |
| `gemini_project_id`, `gemini_input_bucket` | Gemini batch jobs (Vertex AI + Cloud Storage) |
| `cache_dir` | Model download directory (use a workspace, not your home directory, on the cluster) |
| `judgement_files_directory`, `excel_output_directory`, `run_info_csv_path` | Where judge outputs and the job log go |

API keys can also be set as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GEMINI_API_KEY`. Batch runs read further settings from the environment (`ANTHROPIC_MODE`/`GEMINI_MODE`, `*_BATCH_STATE_PATH`, ...); see the class docstrings in `src/model.py`.

## Using the code

All commands are run from the repository root.

### Generate answers
```bash
sbatch scripts/slurm/start-generate-data.sh [answer_generation_model] [output_path]
```

### Rewrite the GPT-4.1 answers
```bash
uv run python src/rewrite_text.py   # target variety and model are set in __main__
```

### Generate judgements and metrics

Open-weight judges on the cluster (works through `tasks_files/meta_tasks.json`):
```bash
sbatch scripts/slurm/start-generate-judgements.sh
```

A single tasks file, locally:
```bash
PYTHONPATH=src uv run python src/main.py --tasks_file tasks_files/tasks_phi-4.json
```

API judges with batch processing (submit, wait for the batch to finish, retrieve):
```bash
bash scripts/bash/claude-send.sh
bash scripts/bash/claude-retrieve.sh
```

Each run writes `judgements.json` files and finishes by creating the Excel overviews in `excel_output_directory`.
To test the pipeline without GPUs or API credits, set `"judge_model_name": "RandomAnswer"` in a tasks file.

### Reasoning analysis
```bash
sbatch scripts/slurm/start-reasoning-analysis.sh
# or: PYTHONPATH=src uv run python src/evaluation/analyze_reasonings.py
```

## Development

```bash
uv run pytest          # tests in tests/
uv run black src tests # formatting
```

## Current state and known issues

- `data/generated_answers/` was cleaned up in commit `f314bde`. The tasks files still reference answer files that were removed: `Llama-2-7b-chat-hf`, `Llama-3.1-8B-Instruct`, `Qwen2-0.5B-Instruct`, `Qwen2.5-3B-Instruct` and the `simple` variant of GPT-4.1. Restore them from git history or update the tasks files before running new judge jobs.
- Judgement files written before commit `53c96d3` store verdicts under `extracted_answers`, newer ones under `extracted_decisions`. The analysis code reads both.
- `rewrite_text.py` only submits the rewriting batch, and only the first 5 answers by default (`limit`). Downloading the results is not automated yet.
- Several analysis scripts (`answer_similarity.py`, `calculate_cost.py`, `plotASR.py`, ...) were one-off analyses for the paper and have their inputs hard-coded.
