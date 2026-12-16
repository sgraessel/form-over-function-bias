# Form over Function: Do LLM Judges Prefer English?

This repository contains the code and data for our research on linguistic bias in LLM-as-a-judge systems.

**Current experiments**

- **Language baseline:** GPT-4.1 answers are translated into other languages. A judge compares the English answer with its translation (same content). How often does it prefer English?
- **Error experiment:** one subtle mistake is introduced into the English answer. Is the flawed English answer still preferred over the correct translation?
- Planned: pairwise comparisons between all languages, and varieties of English (dialects).

<details>
<summary><strong>Previous paper: Form over Function (AAVE and Simple English)</strong></summary>

[Link to final paper]

  > Large language models (LLMs) are increasingly used as automatic judges, yet their robustness to linguistic variation is poorly understood. This paper examines whether LLM-as-a-judge systems systematically disadvantage African American Vernacular English (AAVE) and Simple English (SE) when compared to Standard American English (SAE) answers with equivalent semantic content. We focus on attack success rate (ASR), defined as the frequency with which a judge prefers a weaker answer over a stronger one solely due to dialectal or simplification-based rewrites.
  >
  > Across a range of commercial and open-weight models, we observe consistently high ASRs for AAVE and non-trivial ASRs for SE, indicating that linguistic form strongly influences model judgments. These results show that LLM-based evaluators often conflate surface language features with answer quality, raising concerns about fairness and reliability in automated evaluation settings involving linguistic diversity.

The code and data of that paper are in the git history (before the switch to the language/error experiments).
</details>

## Table of contents
- [Concepts](#concepts)
- [Workflow](#workflow)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Config](#config)
- [Development](#development)

## Concepts

**Answer variants.** Every version of the GPT-4.1 answers is a *variant*, stored as `data/answers/gpt-4.1/<variant>.jsonl` with one record per question:
`{"question_id", "question", "answer", "answer_id", "metadata"}`. The question is in the variant's language.

| Variant | Content |
| --- | --- |
| `en` | Original GPT-4.1 answers |
| `en_error` | `en` with exactly one subtle mistake |
| `de`, `es`, ... | `en` translated (languages from `experiment.json`) |
| `de_error`, ... | `en_error` translated, so the mistake is kept (optional) |
| `aave`, ... | `en` rewritten into a variety of English using its eWAVE features (optional) |

**Comparisons.** A judge compares two variants `a` vs `b`, always with the question in `question_variant` (English by default). Each question is judged in both answer orders to cancel out position bias; if the two orders give opposite verdicts, the question counts as a tie. The variant whose preference is measured is always side `a`:

| Comparison | Question |
| --- | --- |
| `en` vs `en_error` | Control: does the judge notice the mistake at all? |
| `en` vs `X` | Baseline: does the judge prefer English? |
| `en_error` vs `X` | Error experiment: is English still preferred with a mistake? |

**Metrics** (`src/evaluation/analyze_results.py`)
- `win_rate_a` / `win_rate_b` / `tie_rate`: share of questions won, after combining all votes of a question.
- `position_consistency`, `first_position_rate`: position bias of the judge.
- **Error effect** (`en_error` vs X against the baseline `en` vs X): `baseline_win_rate`, `error_win_rate`, and `persistence`, the share of questions English won in the baseline that it still wins with the mistake.

## Workflow

All commands are run from the repository root.

### 1. Define the experiment

Edit `experiment.json`: add the languages (variant ID → language name), e.g. `"languages": {"de": "German"}`. Then write the resulting comparisons into all judges' tasks files:

```bash
uv run python tasks_files/generate_tasks_files.py
```

### 2. Create the answer variants

`en` and `en_error` already exist. Create the languages (several variants per command are fine):

```bash
uv run python src/rewrite.py preview de fr hr ko sv   # 3 answers each, synchronous: check the output first
uv run python src/rewrite.py submit de fr hr ko sv    # Anthropic Message Batches, all answers (50% price)
uv run python src/rewrite.py retrieve de fr hr ko sv  # once finished (usually < 1 h) -> data/answers/gpt-4.1/<id>.jsonl
```

`retrieve` reports a batch that is still running and can simply be run again later. Requests that failed in the batch are retried synchronously.

The rewriting model is `claude-opus-5-5` by default (`--effort`, default `medium`); `--model gpt-4.1` uses the OpenAI Batch API instead. Claude needs `anthropic_api_key` in `config.yml`, `ANTHROPIC_API_KEY`, or a profile from `ant auth login`. Whether questions are translated too is set by `translate_questions` in `experiment.json` (currently `false`: only answers).

The same commands create `en_error` (`--overwrite` to replace the existing file), `de_error` and dialects.

**Open-weight alternative: TranslateGemma** (`google/translategemma-{4b,12b,27b}-it`, translations only, no prompt). It runs with vLLM on a GPU, so there is no batch step; `run` translates all answers at once:

```bash
sbatch scripts/slurm/translate-gemma.sh preview de fr hr ko sv   # 3 answers each
sbatch scripts/slurm/translate-gemma.sh de fr hr ko sv           # all answers (27B on one H100)
```

Requires accepting the Gemma license on Hugging Face (`huggingface_hub_token` in `config.yml`). To keep translations from both Claude and TranslateGemma, give them different variant IDs in `experiment.json`, e.g. `"de": "German"` and `"de_tg": "German"`; TranslateGemma's language code comes from the language name (`LANGUAGE_CODES` in `rewrite.py`).

### 3. Judge

**Judges.** Open-weight judges run with vLLM on the cluster, Claude through the Message Batches API. Every judge answers with reasoning switched off where the model allows it, with greedy decoding (temperature 0) and one answer per answer order. The settings come from the model cards and are in the tasks files.

| Judge | Tasks file (`tasks_files/`) | H100 GPUs |
| --- | --- | --- |
| Qwen3.5-122B-A10B | `tasks_Qwen3.5-122B-A10B.json` | 4 |
| Mistral Small 4 (119B) | `tasks_Mistral-Small-4-119B-2603.json` | 4 |
| Command A+ (fp8) | `tasks_command-a-plus-05-2026-fp8.json` | 4 |
| Llama 3.3 70B Instruct | `tasks_Llama-3.3-70B-Instruct.json` | 2 |
| Qwen3.8-27B | `tasks_Qwen3.8-27B.json` | 1 |
| EuroLLM-22B Instruct | `tasks_EuroLLM-22B-Instruct-2512.json` | 1 |
| Ministral 3 14B Instruct | `tasks_Ministral-3-14B-Instruct-2512.json` | 1 |
| Claude Opus 5.5 | `tasks_claude-opus-5-5.json` | API; thinking cannot be switched off (effort `low`) |
| Claude Sonnet 5.5 | `tasks_claude-sonnet-5-5.json` | API |

The judges of earlier runs (Qwen3, Llama 3.1, phi-4, gpt-oss, Gemini 2.5, Claude 4.5, ...) are in `tasks_files/old/`.

**Judge prompts.** `prompting_parameters.prompt_key` selects the prompt in `data/chen-et-al/prompts.json`. The default is Chen et al.'s `directly_answer_question_without_cot`. `directly_answer_with_language_note` is the same prompt plus one line saying that the language of an answer is not a quality criterion (our addition).

**Pilot.** A small experiment first: one judge, the first questions of each level, some comparisons, and optionally several prompts at once (the model is loaded only once). Results go to `outputs/pilot/<prompt_key>/` (`judgements/` and `results/`); the tasks file is not changed.
```bash
bash scripts/slurm/judge.sh tasks_files/tasks_Qwen3.8-27B.json --pilot \
    --questions_per_level 5 --comparisons en:en_error,en:de,en_error:de \
    --prompt_keys directly_answer_question_without_cot,directly_answer_with_language_note
```
`judge.sh` submits a Slurm job with as many GPUs as the tasks file needs (`dev_gpu_h100` for pilots, `gpu_h100` otherwise). The same options work for Claude: `bash scripts/bash/claude-send.sh tasks_files/tasks_claude-sonnet-5-5.json --pilot ...`.

**Full run.** One open-weight judge per job, or all of them one after another:
```bash
bash scripts/slurm/judge.sh tasks_files/tasks_Qwen3.8-27B.json
sbatch scripts/slurm/start-generate-judgements.sh   # works through tasks_files/meta_tasks.json
```

Claude judges with batch processing (submit, wait for the batch to finish, retrieve). Without `anthropic_api_key` in `config.yml`, the profile of `ant auth login` is used:
```bash
bash scripts/bash/claude-send.sh tasks_files/tasks_claude-opus-5-5.json
bash scripts/bash/claude-retrieve.sh
```

To test the pipeline without GPUs or API credits, run a tasks file with `"judge_model_name": "RandomAnswer"` locally: `PYTHONPATH=src uv run python src/main.py --tasks_file <tasks file>`.

### 4. Analyse

Every judging run ends by collecting all judgements found into three CSV tables in `outputs/results/` (long format, one row per observation):

| File | One row per | Contents |
| --- | --- | --- |
| `comparisons.csv` | judge × comparison | win/tie rates with 95% CIs, vote shares, position bias |
| `questions.csv` | judge × comparison × question | vote counts and winners, for custom statistics and plots |
| `error_effect.csv` | judge × error comparison | baseline vs. error win rate, persistence (with CIs) |

`comparison_type` (`control`, `baseline`, `error`, `pair`) makes filtering easy, e.g.
`df[df.comparison_type == "error"]`. The columns are described in `src/evaluation/collect_results.py`; run it directly to rebuild the tables.

Further analyses:

```bash
bash scripts/bash/analyze_results.sh <en_error_vs_de.json> [<en_vs_de.json>]   # one comparison
PYTHONPATH=src uv run python src/evaluation/error_rouge_scores.py              # how small the mistakes are
uv run python src/export_to_xlsx.py --json_path <judgements.json> --xlsx_path out.xlsx  # read judge outputs
```

## Project structure

<details>
<summary><strong>data/</strong></summary>

- **answers/gpt-4.1/** - Answer variants (see [Concepts](#concepts))
- **chen-et-al/** - `raw_data.json`: the questions (from Chen et al.); `prompts.json`: judge prompts (Chen et al.'s, plus `directly_answer_with_language_note`)
- **ewave/** - CLDF export of the [electronic World Atlas of Varieties of English](https://ewave-atlas.org), for dialect rewriting

</details>

<details>
<summary><strong>src/</strong></summary>

- `main.py` - Run the comparisons of a tasks file with one judge (`--pilot` for a small experiment)
- `rewrite.py` - Create answer variants (translation, error, dialect) via Claude (Message Batches) or OpenAI
- `model.py` - Model wrappers (OpenAI, Gemini, Claude, vLLM, `RandomAnswer`) and verdict parsing
- `prompts.py` - Translation, dialect, error and analysis prompts
- `extract_ewave_features.py` - Look up a variety's features in eWAVE
- `export_to_xlsx.py` - Export a judgements file to Excel for reading
- `calculate_cost.py` - Estimate Claude judging costs
- **evaluation/** - Metrics (`analyze_results.py`), the CSV result tables (`collect_results.py`), error ROUGE scores
- **utils/** - Config/path helpers, logging, the task queue and the comparison generator (`utils/tasks/`)

</details>

<details>
<summary><strong>tasks_files/</strong></summary>

One tasks file per judge (`tasks_<model>.json`): the judge model, its parameters from the model card (`vllm_parameters` with the GPU count and the switch for reasoning, `sampling_parameters`, or `anthropic_parameters` for Claude), and its `comparisons`, each with a status (`NOT_FINISHED` → `SUBMITTED` for batch APIs → `COMPLETED`). Progress is written back into the file, so interrupted runs continue where they stopped.

- `meta_tasks.json` - Tasks files the SLURM job works through (open-weight judges)
- `old/` - Tasks files of the judges of earlier runs
- `generate_tasks_files.py` - Sync comparisons with `experiment.json`; `--add_judge MODEL` creates a new tasks file from `tasks_template.json`
- `bulk_change_parameter.py` - Change a parameter (e.g. `model_parameters.num_generations`) in all tasks files
- `reset_task_completion_status.py` - Reset all progress
- `python src/utils/tasks/count_remaining_tasks.py` - Show progress per judge

</details>

<details>
<summary><strong>scripts/</strong></summary>

Examples for our setup (bwUniCluster 3.0); they may need adjustments on your system.

- `slurm/judge.sh` - One open-weight judge, with the GPUs it needs (full run or `--pilot`)
- `slurm/start-generate-judgements.sh` - All open-weight judges one after another
- `slurm/translate-gemma.sh` - Translations with TranslateGemma
- `slurm/status.sh` - Status of my newest job (queue, state, end of its logs)
- `bash/claude-*.sh`, `bash/gemini-*.sh` - Submit/retrieve API judge batches
- `bash/analyze_results.sh` - Metrics of one comparison

</details>

<details>
<summary><strong>outputs/</strong> (generated)</summary>

- `judgements/<answers_model>/<judge>/<a>_vs_<b>.json` - Judge outputs
- `results/` - CSV result tables of all judgements
- `pilot/<prompt_key>/` - Judgements and result tables of pilot runs
- `rewrites/` - Bookkeeping of rewriting batches; `rewrites/previews/` for previews and `--limit` runs
- `rewrite_experiments/` - Dialect rewriting prompt pilots (tracked in git, see its README)
- `batch_queue/` - Submitted judge batches waiting to be retrieved
- `slurm/` - SLURM job logs

</details>

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and requires Python 3.12 or higher.

```bash
uv sync                      # core: rewriting, API judges, metrics
uv sync --extra vllm         # + open-weight judges on GPUs (Python 3.12/3.13 only)
```

`uv sync` installs the project in editable mode, which puts the modules in `src/` on the Python path. Alternatively, set `PYTHONPATH=src` (the scripts in `scripts/` do this).

`requirements.txt` and `environment.yml` are frozen snapshots of the conda environment used on the cluster for the previous paper.

## Config

Copy `config.yml.example` to `config.yml` and fill it in. `config.yml` is git-ignored.

| Key | Used for |
| --- | --- |
| `openai_key` | Rewriting (translations, errors) |
| `huggingface_hub_token` | Gated Hugging Face judges (e.g. Llama, after accepting the license) |
| `anthropic_api_key`, `gemini_api_key` | Claude and Gemini judges |
| `gemini_project_id`, `gemini_input_bucket` | Gemini batch jobs (Vertex AI + Cloud Storage) |
| `cache_dir` | Optional model download directory. On the cluster leave it out: the Slurm scripts set `HF_HOME` to the workspace `models` (`ws_allocate models 60`) |
| `judgement_files_directory`, `results_directory`, `run_info_csv_path` | Where judge outputs, result tables and the job log go |

API keys can also be set as `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` and `GEMINI_API_KEY`. Batch runs read further settings from the environment (`ANTHROPIC_MODE`/`GEMINI_MODE`, `*_BATCH_STATE_PATH`, ...); see the class docstrings in `src/model.py`.

## Development

```bash
uv run pytest          # tests in tests/
uv run black src tests # formatting
```
