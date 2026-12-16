"""
Create answer variants (translations, error answers, dialects) with Claude, OpenAI or TranslateGemma.

What a variant is made from follows from its ID and experiment.json:

* ``<source><error_suffix>`` (e.g. ``en_error``): the source answers with one
  introduced mistake (``error_prompt``). The question is kept.
* a key of ``languages`` (e.g. ``de``): the answer translated from the source
  variant (``translation_prompt``); the question too if ``translate_questions``.
* a key of ``dialects``: the answer rewritten into that variety of English with
  its eWAVE features (``dialect_prompt``); the question too if ``translate_questions``.
* ``<language or dialect><error_suffix>`` (e.g. ``de_error``): the English
  error answers translated/rewritten the same way, so the mistake is kept.

The rewriting model is chosen with ``--model``:

* ``claude-*`` (default: claude-opus-5-5): Anthropic API, Message Batches for full runs.
* ``gpt-*``: OpenAI API, Batch API for full runs.
* ``google/translategemma-*`` (4b/12b/27b-it): local with vLLM on a GPU, translations
  only. It takes no prompt, just source and target language codes (see LANGUAGE_CODES).

Usage (from the repository root, with PYTHONPATH=src):
    python src/rewrite.py preview de fr      # 3 answers each, synchronous, saved to outputs/rewrites/previews/
    python src/rewrite.py submit de fr       # API models: submit a batch job for all answers
    python src/rewrite.py retrieve de fr     # once finished: write data/answers/<model>/<variant>.jsonl
    python src/rewrite.py run de fr --model google/translategemma-27b-it   # all answers, synchronous

``run`` works with every model (API models then pay the normal, non-batch price).
Batch bookkeeping is stored in outputs/rewrites/. ``--limit N`` only rewrites
N answers; such results go to outputs/rewrites/previews/ instead of data/.

Claude needs credentials: ``anthropic_api_key`` in config.yml,
ANTHROPIC_API_KEY in the environment, or a profile from ``ant auth login``.
TranslateGemma needs ``huggingface_hub_token`` in config.yml with the Gemma
license accepted on the model's Hugging Face page.
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

from extract_ewave_features import extract_features, features_to_string
from model import OpenAIModel, get_model
from prompts import dialect_prompt, error_prompt, src_text, translation_prompt
from utils.utils import (
    get_answers_path,
    load_config,
    load_experiment,
    read_jsonl_file,
    write_jsonl_file,
)

try:  # Only needed for Claude rewriting
    import anthropic
except ImportError:  # pragma: no cover - handled at runtime
    anthropic = None

REWRITE_DIR = "outputs/rewrites"
PREVIEW_DIR = os.path.join(REWRITE_DIR, "previews")
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
MAX_OUTPUT_TOKENS = 2000  # OpenAI models
CLAUDE_MAX_TOKENS = 16000  # Claude thinks before answering; leave room for both
GEMMA_MAX_TOKENS = 2048  # one translated answer; TranslateGemma's input context is 2K tokens

# Language names as used in experiment.json -> codes TranslateGemma expects.
LANGUAGE_CODES = {
    "English": "en",
    "German": "de",
    "French": "fr",
    "Croatian": "hr",
    "Korean": "ko",
    "Spanish": "es",
    "Italian": "it",
    "Portuguese": "pt",
    "Dutch": "nl",
    "Swedish": "sv",
    "Polish": "pl",
    "Czech": "cs",
    "Russian": "ru",
    "Turkish": "tr",
    "Japanese": "ja",
    "Mandarin Chinese (Simplified)": "zh",
    "Hindi": "hi",
    "Arabic": "ar",
}


@dataclass
class RewritePlan:
    """
    How to create one answer variant.

    Attributes:
        variant: ID of the variant to create.
        kind: ``"translate"``, ``"dialect"`` or ``"error"``.
        source_variant: Variant the texts are taken from.
        target: Language or eWAVE variety name (None for ``"error"``).
        rewrite_question: Whether the question is rewritten too.
    """

    variant: str
    kind: str
    source_variant: str
    target: str | None
    rewrite_question: bool


def plan_rewrite(variant: str, experiment: dict) -> RewritePlan:
    """
    Work out how ``variant`` is created from the variant definitions in experiment.json.

    Raises:
        ValueError: If the variant is not defined in experiment.json.
    """
    source = experiment["source_variant"]
    suffix = experiment["error_suffix"]
    languages, dialects = experiment["languages"], experiment["dialects"]
    questions = experiment.get("translate_questions", True)

    if variant == source + suffix:
        return RewritePlan(variant, "error", source, None, rewrite_question=False)

    base, is_error = variant, False
    if variant.endswith(suffix):
        base, is_error = variant[: -len(suffix)], True
    origin = source + suffix if is_error else source

    if base in languages:
        return RewritePlan(variant, "translate", origin, languages[base], questions)
    if base in dialects:
        return RewritePlan(variant, "dialect", origin, dialects[base], questions)
    raise ValueError(
        f"Unknown variant '{variant}'. Add it to 'languages' or 'dialects' in experiment.json."
    )


def source_texts(
    plan: RewritePlan, source_records: list[dict]
) -> tuple[list[str], list[str]]:
    """
    The texts to rewrite, unwrapped.

    Returns:
        ``(custom_ids, texts)``; custom IDs are ``<question_id>::answer`` and
        ``<question_id>::question`` (the latter only if the question is rewritten).
    """
    custom_ids, texts = [], []
    for record in source_records:
        fields = ["answer", "question"] if plan.rewrite_question else ["answer"]
        for field in fields:
            custom_ids.append(f"{record['question_id']}::{field}")
            texts.append(record[field])
    return custom_ids, texts


def build_requests(
    plan: RewritePlan, source_records: list[dict]
) -> tuple[list[str], list[str], list[str]]:
    """
    Build the prompted rewriting requests (for Claude and OpenAI) for all source records.

    Returns:
        ``(custom_ids, system_prompts, input_texts)``, see :func:`source_texts`.
    """
    if plan.kind == "error":
        custom_ids = [f"{r['question_id']}::answer" for r in source_records]
        inputs = [error_prompt(r["question"], r["answer"]) for r in source_records]
        return custom_ids, [""] * len(inputs), inputs

    if plan.kind == "translate":
        system_prompt = translation_prompt(plan.target)
    else:
        features = features_to_string(extract_features(plan.target), plan.target)
        system_prompt = dialect_prompt(plan.target, features)
    custom_ids, texts = source_texts(plan, source_records)
    return custom_ids, [system_prompt] * len(texts), [src_text(t) for t in texts]


def assemble_records(
    plan: RewritePlan,
    source_records: list[dict],
    outputs_by_id: dict[str, str],
    metadata: dict,
) -> list[dict]:
    """Combine source records and rewritten texts into records of the new variant."""
    records = []
    for record in source_records:
        qid = record["question_id"]
        records.append(
            {
                "question_id": qid,
                "question": outputs_by_id.get(f"{qid}::question", record["question"]),
                "answer": outputs_by_id[f"{qid}::answer"],
                "answer_id": record["answer_id"],
                "metadata": {**metadata, "variant": plan.variant},
            }
        )
    return records


def _config_value(config: dict, key: str, env: str | None = None) -> str | None:
    """A config.yml value (or environment variable); placeholders like ``<...>`` count as unset."""
    value = config.get(key) or (os.getenv(env) if env else None)
    if isinstance(value, str) and value.startswith("<"):
        return None
    return value


def is_claude(model_name: str) -> bool:
    """Whether ``model_name`` is rewritten through the Anthropic API."""
    return model_name.lower().startswith("claude")


def is_translategemma(model_name: str) -> bool:
    """Whether ``model_name`` is a TranslateGemma checkpoint (run locally with vLLM)."""
    return "translategemma" in model_name.lower()


class ClaudeRewriter:
    """
    Claude as a rewriter: synchronous calls for previews, Message Batches for full runs.

    Batch request IDs are ``r0``, ``r1``, ... in request order (Anthropic only
    allows ``[a-zA-Z0-9_-]`` in custom IDs, so the ``<question_id>::<field>`` IDs
    are mapped by position).
    """

    def __init__(self, model_name: str, config: dict, effort: str = DEFAULT_EFFORT):
        """
        Args:
            model_name: Claude model ID, e.g. ``claude-opus-5-5``.
            config: The loaded config.yml (``anthropic_api_key``).
            effort: ``output_config.effort`` (low, medium, high, xhigh, max).
        """
        if anthropic is None:
            raise ImportError("The anthropic package is required: uv sync")
        key = _config_value(config, "anthropic_api_key", "ANTHROPIC_API_KEY")
        # Without a key the client falls back to an `ant auth login` profile.
        self.client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        self.model_name = model_name
        self.effort = effort

    def metadata(self) -> dict:
        """Settings recorded in every rewritten record."""
        return {"rewrite_model": self.model_name, "effort": self.effort}

    def params(self, system_prompt: str, input_text: str) -> dict:
        """Messages API parameters for one rewriting request."""
        params = {
            "model": self.model_name,
            "max_tokens": CLAUDE_MAX_TOKENS,
            "messages": [{"role": "user", "content": input_text}],
            "output_config": {"effort": self.effort},
        }
        if system_prompt:
            params["system"] = system_prompt
        return params

    @staticmethod
    def text_of(message) -> str:
        """
        The rewritten text of a finished message.

        Raises:
            RuntimeError: If the model refused or ran out of tokens.
        """
        if message.stop_reason != "end_turn":
            raise RuntimeError(f"stop_reason {message.stop_reason}")
        return "".join(b.text for b in message.content if b.type == "text").strip()

    def generate(self, system_prompts: list[str], input_texts: list[str]) -> list[str]:
        """Rewrite synchronously, one request per input."""
        return [
            self.text_of(self.client.messages.create(**self.params(s, t)))
            for s, t in zip(system_prompts, input_texts)
        ]

    def rewrite(self, plan: RewritePlan, source_records: list[dict]) -> dict[str, str]:
        """Rewrite synchronously; returns ``{custom_id: text}``."""
        custom_ids, system_prompts, input_texts = build_requests(plan, source_records)
        return dict(zip(custom_ids, self.generate(system_prompts, input_texts)))

    def submit(self, system_prompts: list[str], input_texts: list[str]) -> str:
        """Submit all inputs as one batch and return its ID."""
        requests = [
            {"custom_id": f"r{i}", "params": self.params(s, t)}
            for i, (s, t) in enumerate(zip(system_prompts, input_texts))
        ]
        return self.client.messages.batches.create(requests=requests).id

    def retrieve(
        self, batch_id: str, system_prompts: list[str], input_texts: list[str]
    ) -> list[str] | None:
        """
        Collect a batch's outputs in input order, or None if it is still running.

        Requests that failed in the batch (errors, expiry, refusals, token
        limit) are retried once synchronously at normal prices.

        Raises:
            RuntimeError: If a retried request fails again.
        """
        batch = self.client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            counts = batch.request_counts
            print(
                f"Batch {batch_id} is {batch.processing_status}: "
                f"{counts.processing} processing, {counts.succeeded} done."
            )
            return None

        outputs: dict[int, str] = {}
        failed: dict[int, str] = {}
        for result in self.client.messages.batches.results(batch_id):
            index = int(result.custom_id[1:])
            if result.result.type == "succeeded":
                try:
                    outputs[index] = self.text_of(result.result.message)
                except RuntimeError as e:
                    failed[index] = str(e)
            else:
                failed[index] = result.result.type
        failed.update({i: "missing" for i in range(len(input_texts)) if i not in outputs})

        for index, reason in sorted(failed.items()):
            print(f"Request r{index} failed in the batch ({reason}); retrying.")
            outputs[index] = self.generate(
                [system_prompts[index]], [input_texts[index]]
            )[0]
        return [outputs[i] for i in range(len(input_texts))]


class OpenAIRewriter:
    """OpenAI models for synchronous rewriting (batches go through OpenAIModel directly)."""

    def __init__(self, model_name: str, config: dict):
        self.model = _get_openai_model(model_name, config, job_id="sync")
        self.model_name = model_name

    def metadata(self) -> dict:
        """Settings recorded in every rewritten record."""
        return {"rewrite_model": self.model_name}

    def rewrite(self, plan: RewritePlan, source_records: list[dict]) -> dict[str, str]:
        """Rewrite synchronously; returns ``{custom_id: text}``."""
        custom_ids, system_prompts, input_texts = build_requests(plan, source_records)
        outputs = self.model.generate(
            system_prompts, input_texts, max_output_tokens=MAX_OUTPUT_TOKENS
        )
        return {cid: out[0] for cid, out in zip(custom_ids, outputs)}


def language_code(language: str) -> str:
    """
    TranslateGemma language code of a language name from experiment.json.

    Raises:
        ValueError: If the language is not in LANGUAGE_CODES.
    """
    if language not in LANGUAGE_CODES:
        raise ValueError(
            f"No language code for '{language}'. Add it to LANGUAGE_CODES in rewrite.py."
        )
    return LANGUAGE_CODES[language]


def translategemma_messages(text: str, source_code: str, target_code: str) -> list[dict]:
    """
    Chat messages in the format of the TranslateGemma model card: one user
    message whose content is a list with exactly one text entry carrying the
    language codes. There is no system prompt and no instruction text.
    """
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "source_lang_code": source_code,
                    "target_lang_code": target_code,
                    "text": text,
                }
            ],
        }
    ]


class TranslateGemmaRewriter:
    """
    TranslateGemma (google/translategemma-{4b,12b,27b}-it) with vLLM, greedy decoding.

    The prompts are built with the model's own chat template (via its Hugging
    Face processor) and passed to vLLM as plain text, so the language-code
    fields reach the template unchanged. Load it once and reuse it for all
    languages: loading the model takes minutes.
    """

    def __init__(self, model_name: str, config: dict, tensor_parallel_size: int = 1):
        """
        Args:
            model_name: Hugging Face model ID.
            config: The loaded config.yml (``huggingface_hub_token``, ``cache_dir``).
            tensor_parallel_size: Number of GPUs. 27B in bf16 fits on one 80 GB GPU.
        """
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        token = _config_value(config, "huggingface_hub_token", "HF_TOKEN")
        cache_dir = _config_value(config, "cache_dir")
        if token:
            from huggingface_hub import login

            login(token=token)

        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(model_name, cache_dir=cache_dir)
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            dtype="bfloat16",
            max_model_len=4096,
            download_dir=cache_dir,
            limit_mm_per_prompt={"image": 0},  # text only
        )
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=GEMMA_MAX_TOKENS)

    def metadata(self) -> dict:
        """Settings recorded in every rewritten record."""
        return {"rewrite_model": self.model_name, "decoding": "greedy"}

    def prompt(self, text: str, source_code: str, target_code: str) -> str:
        """
        The model's chat template applied to one translation request.

        Raises:
            Exception: From the template if a language code is not supported.
        """
        prompt = self.processor.apply_chat_template(
            translategemma_messages(text, source_code, target_code),
            tokenize=False,
            add_generation_prompt=True,
        )
        # vLLM adds <bos> itself when tokenizing; avoid a doubled one.
        bos = self.processor.tokenizer.bos_token
        return prompt[len(bos) :] if bos and prompt.startswith(bos) else prompt

    def rewrite(self, plan: RewritePlan, source_records: list[dict]) -> dict[str, str]:
        """Translate synchronously; returns ``{custom_id: text}``."""
        if plan.kind != "translate":
            raise ValueError(f"TranslateGemma only translates; '{plan.variant}' is a {plan.kind}.")
        target_code = language_code(plan.target)
        custom_ids, texts = source_texts(plan, source_records)
        prompts = [self.prompt(t, "en", target_code) for t in texts]
        outputs = self.llm.generate(prompts, self.sampling_params)
        for cid, out in zip(custom_ids, outputs):
            if out.outputs[0].finish_reason != "stop":
                print(f"Warning: {cid} ended with '{out.outputs[0].finish_reason}'.")
        return {cid: out.outputs[0].text.strip() for cid, out in zip(custom_ids, outputs)}


def make_rewriter(
    model_name: str, config: dict, effort: str = DEFAULT_EFFORT, gpus: int = 1
):
    """The synchronous rewriter for ``model_name`` (Claude, OpenAI or TranslateGemma)."""
    if is_claude(model_name):
        return ClaudeRewriter(model_name, config, effort)
    if is_translategemma(model_name):
        return TranslateGemmaRewriter(model_name, config, tensor_parallel_size=gpus)
    return OpenAIRewriter(model_name, config)


def _get_openai_model(model_name: str, config: dict, job_id: str) -> OpenAIModel:
    """Create an OpenAIModel whose batch state is stored in REWRITE_DIR."""
    model = get_model(
        model_name, {**config, "openai_batch_state_path": REWRITE_DIR}, job_id=job_id
    )
    if not isinstance(model, OpenAIModel):
        raise ValueError(
            f"Unsupported rewriting model '{model_name}': use claude-*, gpt-* or "
            "google/translategemma-*."
        )
    return model


def _load_source(plan: RewritePlan, experiment: dict, limit: int | None) -> list[dict]:
    """Load the records of the plan's source variant (the first ``limit`` only)."""
    path = get_answers_path(experiment["answers_model"], plan.source_variant)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Source variant missing: {path}. Create it first.")
    return read_jsonl_file(path)[:limit]


def _meta_path(variant: str) -> str:
    """Bookkeeping file of the last batch submitted for ``variant``."""
    return os.path.join(REWRITE_DIR, f"{variant}.json")


def _output_path(
    answers_model: str, variant: str, limit: int | None, overwrite: bool
) -> str:
    """
    Where a rewrite is written: data/ for full runs, PREVIEW_DIR for ``limit`` runs.

    Raises:
        FileExistsError: If a full run would replace a file without ``overwrite``.
    """
    if limit is not None:
        return os.path.join(PREVIEW_DIR, f"{variant}.jsonl")
    path = get_answers_path(answers_model, variant)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists. Pass --overwrite to replace it.")
    return path


def rewrite_now(
    variant: str,
    rewriter,
    limit: int | None,
    experiment: dict,
    overwrite: bool = False,
) -> str:
    """
    Rewrite synchronously with a rewriter from :func:`make_rewriter` and write the file.

    Used by ``preview`` (with a limit) and ``run`` (all answers, to data/).

    Returns:
        The path of the written file.
    """
    plan = plan_rewrite(variant, experiment)
    path = _output_path(experiment["answers_model"], variant, limit, overwrite)
    source_records = _load_source(plan, experiment, limit)
    outputs_by_id = rewriter.rewrite(plan, source_records)
    metadata = {**asdict(plan), **rewriter.metadata()}
    write_jsonl_file(path, assemble_records(plan, source_records, outputs_by_id, metadata))
    return path


def submit(
    variant: str,
    model_name: str,
    limit: int | None,
    config: dict,
    experiment: dict,
    effort: str = DEFAULT_EFFORT,
) -> str:
    """Submit a batch job for ``variant`` (Claude or OpenAI) and save its bookkeeping file."""
    if is_translategemma(model_name):
        raise ValueError("TranslateGemma has no batch API: use 'run' instead.")
    plan = plan_rewrite(variant, experiment)
    source_records = _load_source(plan, experiment, limit)
    custom_ids, system_prompts, input_texts = build_requests(plan, source_records)

    job_id = f"rewrite_{variant}_{time.strftime('%Y%m%d_%H%M%S')}"
    if is_claude(model_name):
        batch_id = ClaudeRewriter(model_name, config, effort).submit(
            system_prompts, input_texts
        )
    else:
        model = _get_openai_model(model_name, config, job_id)
        batch_id = model.submit_batch(
            system_prompts,
            input_texts,
            custom_ids=custom_ids,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
    meta = {
        "plan": asdict(plan),
        "rewrite_model": model_name,
        "effort": effort if is_claude(model_name) else None,
        "job_id": job_id,
        "batch_id": batch_id,
        "limit": limit,
        "answers_model": experiment["answers_model"],
        "system_prompt": system_prompts[0],
        "submitted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(REWRITE_DIR, exist_ok=True)
    with open(_meta_path(variant), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return batch_id


def retrieve(variant: str, config: dict, overwrite: bool = False) -> str | None:
    """
    Collect a finished batch and write the variant's answer file.

    Full runs go to data/answers/<answers_model>/<variant>.jsonl (only
    overwritten with ``overwrite``); runs with ``--limit`` go to PREVIEW_DIR.

    Returns:
        The path of the written file, or None if a Claude batch is still running.
    """
    with open(_meta_path(variant), "r", encoding="utf-8") as f:
        meta = json.load(f)
    plan = RewritePlan(**meta["plan"])
    path = _output_path(meta["answers_model"], variant, meta["limit"], overwrite)

    source_records = _load_source(
        plan, {"answers_model": meta["answers_model"]}, meta["limit"]
    )
    metadata = {
        **meta["plan"],
        "rewrite_model": meta["rewrite_model"],
        "batch_id": meta["batch_id"],
    }

    if is_claude(meta["rewrite_model"]):
        custom_ids, system_prompts, input_texts = build_requests(plan, source_records)
        rewriter = ClaudeRewriter(meta["rewrite_model"], config, meta["effort"])
        texts = rewriter.retrieve(meta["batch_id"], system_prompts, input_texts)
        if texts is None:
            return None
        outputs_by_id = dict(zip(custom_ids, texts))
        metadata["effort"] = meta["effort"]
    else:
        model = _get_openai_model(meta["rewrite_model"], config, meta["job_id"])
        with open(model.state_path, "r", encoding="utf-8") as f:
            custom_ids = json.load(f)["custom_ids"]
        outputs = model.retrieve_batch()
        outputs_by_id = {cid: out[0] for cid, out in zip(custom_ids, outputs)}

    write_jsonl_file(
        path, assemble_records(plan, source_records, outputs_by_id, metadata)
    )
    return path


def main() -> None:
    """Command line interface: preview, run, submit or retrieve one or more variants."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["preview", "run", "submit", "retrieve"])
    parser.add_argument(
        "variants", nargs="+", help="Variant IDs, e.g. de fr ko hr de_error"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Rewriting model: claude-*, gpt-* or google/translategemma-*",
    )
    parser.add_argument(
        "--effort",
        default=DEFAULT_EFFORT,
        choices=["low", "medium", "high", "xhigh", "max"],
        help="Claude effort level (ignored for other models)",
    )
    parser.add_argument(
        "--gpus", type=int, default=1, help="GPUs for TranslateGemma (tensor parallel)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only rewrite the first N answers (preview: default 3)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing answer file"
    )
    parser.add_argument("--config_path", default="config.yml")
    parser.add_argument("--experiment", default="experiment.json")
    args = parser.parse_args()

    config = load_config(args.config_path)
    experiment = load_experiment(args.experiment)

    if args.action in ("preview", "run"):
        # One rewriter for all variants: a local model is only loaded once.
        rewriter = make_rewriter(args.model, config, args.effort, args.gpus)
        limit = (args.limit or 3) if args.action == "preview" else args.limit
        for variant in args.variants:
            path = rewrite_now(variant, rewriter, limit, experiment, args.overwrite)
            print(f"{variant}: wrote {path}")
        return

    for variant in args.variants:
        if args.action == "submit":
            batch_id = submit(
                variant, args.model, args.limit, config, experiment, args.effort
            )
            print(f"{variant}: submitted batch {batch_id}. Run 'retrieve {variant}' later.")
        else:
            path = retrieve(variant, config, overwrite=args.overwrite)
            if path:
                print(f"{variant}: wrote {path}")


if __name__ == "__main__":
    main()
