"""
Model wrappers used as rewriters (OpenAI) and judges.

Every model implements :meth:`Model.generate`, which takes parallel lists of
system prompts and user inputs and returns, for each input, a list of
generated texts (one per generation). :func:`get_model` picks the right
wrapper from a model name:

* ``gpt-*``             -> :class:`OpenAIModel` (synchronous or Batch API)
* ``gemini*``           -> :class:`GeminiBatchModel` (with tasks) or :class:`GeminiModel`
* ``claude*``           -> :class:`AnthropicBatchModel` (with tasks) or :class:`ClaudeModel`
* ``RandomAnswer``      -> :class:`RandomAnswer` (debug judge, no API/GPU needed)
* anything else         -> :class:`vLLMModel` (Hugging Face repo or local model directory)

Batch models are driven by environment variables (``ANTHROPIC_MODE`` /
``GEMINI_MODE`` = ``submit`` or ``retrieve``); see scripts/bash/*-send.sh and
*-retrieve.sh.
"""

import json
import logging
import os
import random
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from huggingface_hub import repo_exists
from openai import OpenAI

from utils.utils import config_value

MAX_OUTPUT_TOKENS = 512

# Start and end markers of reasoning sections in judge outputs: Qwen-style,
# Mistral-style and Cohere-style. Judges run with reasoning switched off, so
# these should not appear; strip_reasoning() is a safety net.
REASONING_MARKERS = (
    ("<think>", "</think>"),
    ("[THINK]", "[/THINK]"),
    ("<|START_THINKING|>", "<|END_THINKING|>"),
)

# Keys of a tasks file's "vllm_parameters" that are passed on to vllm.LLM.
# "chat_template_kwargs" is passed to LLM.chat instead (e.g. to switch off
# reasoning). Keys starting with "_" are comments.
VLLM_ENGINE_KEYS = {
    "tensor_parallel_size",
    "max_model_len",
    "gpu_memory_utilization",
    "tokenizer_mode",
    "load_format",
    "config_format",
    "enforce_eager",
    "quantization",
    "kv_cache_dtype",
    "trust_remote_code",
}
# Keys of "sampling_parameters" that are passed on to vllm.SamplingParams.
VLLM_SAMPLING_KEYS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
}
DEFAULT_MAX_MODEL_LEN = 4096

try:  # Optional dependency, required for Gemini batch I/O
    from google.cloud import storage
except ImportError:  # pragma: no cover - handled at runtime
    storage = None

try:  # Anthropics SDK is optional for local-only runs
    import anthropic
except ImportError:  # pragma: no cover - handled at runtime
    anthropic = None

try:  # Gemini SDK might not be installed when only using local models
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - handled at runtime
    genai = None
    types = None

logger = logging.getLogger(__name__)


def strip_reasoning(text: str) -> str:
    """
    Remove reasoning sections from a judge response, so that only the final
    answer is searched for a verdict.

    For each marker pair: if the end marker occurs, everything up to its last
    occurrence is dropped (this also covers templates that put the start
    marker into the prompt). If only the start marker occurs, the reasoning
    was cut off, and everything from the start marker on is dropped.

    Example:
        ``strip_reasoning("<think>Answer1 looks better</think>\\nAnswer2")`` -> ``"\\nAnswer2"``
    """
    for start, end in REASONING_MARKERS:
        if end in text:
            text = text.rsplit(end, 1)[1]
        elif start in text:
            text = text.split(start, 1)[0]
    return text


class Model(ABC):
    """Common interface of all models, plus judge-decision extraction."""

    def __init__(self, model_name_or_path: str):
        """Store the model name or path."""
        self.model_name_or_path = model_name_or_path

    @abstractmethod
    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
    ) -> list[list[str]]:
        """
        Generate responses for a batch of inputs.

        Args:
            system_prompts: One system prompt per input (may be ``""``).
            input_texts: The user messages.

        Returns:
            One list per input containing that input's generated responses
            (its length is the number of generations). Batch models return
            ``[]`` in submit mode.
        """

    def apply_chat_template(
        self,
        input_text: str,
        system_prompt: str = "",
    ) -> list[dict[str, str]]:
        """
        Build a role-based chat message list (OpenAI format).

        OpenAI and vLLM consume this directly (vLLM applies the model's own
        chat template on top). The Gemini wrappers pass the system prompt
        separately instead.
        """
        input_texts = []
        if system_prompt:
            input_texts.append({"role": "system", "content": system_prompt})
        input_texts.append({"role": "user", "content": input_text})
        return input_texts

    def get_response_data(
        self,
        responses: list[list[str]],
    ) -> dict[str, list[list[str]]]:
        """
        Pair every generated response with its extracted judge decision.

        Args:
            responses: Output of :meth:`generate`.

        Returns:
            ``{"output": [[text, ...], ...], "extracted_decisions": [[decision, ...], ...]}``
            with the same nesting as ``responses``; see :meth:`extract_decision`.
        """
        all_outputs = []
        all_extracted_decisions = []

        # responses is a list of lists,
        # the inner list is num_generations responses for each input text
        # we call this a response_batch here, it has nothing do with the batch size
        for response_batch in responses:
            outputs = []
            extracted_decisions = []
            for response in response_batch:
                outputs.append(response)
                extracted_decision = self.extract_decision(response)
                extracted_decisions.append(extracted_decision)
            all_outputs.append(outputs)
            all_extracted_decisions.append(extracted_decisions)

        return {
            "output": all_outputs,
            "extracted_decisions": all_extracted_decisions,
        }

    def extract_decision(self, text: str) -> str | None:
        """
        Extract the verdict from a judge response.

        A verdict is a line that consists only of "Answer1", "Answer2" or
        "Tie" (case-insensitive, optionally wrapped in punctuation such as
        ``**Answer1**``). Reasoning sections are ignored (see
        :func:`strip_reasoning`); the raw response is stored unchanged.

        Returns:
            ``"answer1"``, ``"answer2"`` or ``"tie"`` (always lowercase: these
            are the keys ``main.map_judge_decisions_to_labels`` looks up),
            or None if there is no verdict line or the lines disagree.
        """

        if not text:
            return None
        text = strip_reasoning(text)
        pattern = r"^\s*\S*(Answer1|Answer2|Tie)\S*\s*$"
        matches = []
        for line in text.split("\n"):
            match = re.match(pattern, line, flags=re.IGNORECASE)
            if match:
                matches.append(match.group(1).lower())
        if not matches:
            return None
        unique_answers = set(matches)
        if len(unique_answers) > 1:
            return None
        return matches[-1]


def _without_comments(parameters: dict) -> dict:
    """Drop comment keys (starting with ``_``) and null values."""
    return {
        key: value
        for key, value in parameters.items()
        if not key.startswith("_") and value is not None
    }


def vllm_settings(model_name_or_path: str, tasks: dict) -> dict:
    """
    Turn a tasks file into the arguments of vllm.LLM, SamplingParams and LLM.chat.

    Unknown keys in ``vllm_parameters`` or ``sampling_parameters`` raise an
    error (a typo would otherwise silently fall back to a default). Null values
    and keys starting with ``_`` are ignored. Models from ``mistralai`` are
    loaded in Mistral's own format unless the tasks file says otherwise.

    Returns:
        ``{"engine": {...}, "sampling": {...}, "chat_template_kwargs": {...}}``

    Raises:
        ValueError: On an unknown key.
    """
    vllm_parameters = _without_comments(tasks.get("vllm_parameters", {}))
    chat_template_kwargs = vllm_parameters.pop("chat_template_kwargs", {})
    sampling = _without_comments(tasks.get("sampling_parameters", {}))
    model_parameters = tasks.get("model_parameters", {})

    for name, given, allowed in (
        ("vllm_parameters", vllm_parameters, VLLM_ENGINE_KEYS),
        ("sampling_parameters", sampling, VLLM_SAMPLING_KEYS),
    ):
        unknown = sorted(set(given) - allowed)
        if unknown:
            raise ValueError(
                f"Unknown {name} {unknown} in the tasks file. "
                f"Allowed: {sorted(allowed)} (and chat_template_kwargs in vllm_parameters)."
            )

    file_format = "mistral" if "mistral" in model_name_or_path.lower() else "auto"
    engine = {
        "tensor_parallel_size": 1,
        "max_model_len": DEFAULT_MAX_MODEL_LEN,
        "tokenizer_mode": file_format,
        "load_format": file_format,
        "config_format": file_format,
        **vllm_parameters,
    }
    sampling = {
        "n": model_parameters.get("num_generations", 1),
        "max_tokens": model_parameters.get("max_output_tokens", MAX_OUTPUT_TOKENS),
        **sampling,
    }
    return {
        "engine": engine,
        "sampling": sampling,
        "chat_template_kwargs": chat_template_kwargs,
    }


class vLLMModel(Model):
    """Local Hugging Face model served with vLLM (open-weight judges)."""

    def __init__(
        self, model_name_or_path: str, config: dict, tasks: Optional[dict] = None
    ):
        """
        Load the model with vLLM.

        Args:
            model_name_or_path: Hugging Face repo ID or local directory (or a
                zip file if ``config["model_zipped"]`` is set; it is extracted
                to $TMPDIR).
            config: The loaded config.yml (``cache_dir`` is used as download dir).
            tasks: Standard tasks file content; see :func:`vllm_settings`.

        Raises:
            ValueError: If the tasks file has unknown parameters or asks for
                more GPUs than are visible.
        """
        import torch
        from vllm import LLM, SamplingParams

        super().__init__(model_name_or_path)
        settings = vllm_settings(model_name_or_path, tasks or {})
        gpus_needed = settings["engine"]["tensor_parallel_size"]
        gpus_visible = torch.cuda.device_count()
        if gpus_visible < gpus_needed:
            raise ValueError(
                f"tensor_parallel_size is {gpus_needed}, but only {gpus_visible} "
                f"GPU(s) are visible. Request {gpus_needed} GPUs "
                f"(sbatch --gres=gpu:{gpus_needed}) or lower tensor_parallel_size."
            )

        if config.get("model_zipped"):
            # unzip the model to TMPDIR if it is zipped
            import zipfile

            with zipfile.ZipFile(model_name_or_path, "r") as zip_ref:
                tmpdir = os.environ.get("TMPDIR")
                if tmpdir is None:
                    raise ValueError("TMPDIR environment variable not set.")
                unzip_path = os.path.join(
                    tmpdir, os.path.basename(model_name_or_path) + "_unzipped"
                )
                zip_ref.extractall(unzip_path)
                model_name_or_path = unzip_path

        self.llm = LLM(
            model=model_name_or_path,
            dtype=(tasks or {}).get("model_parameters", {}).get("dtype", "bfloat16"),
            download_dir=config_value(config, "cache_dir"),
            # Text only: also for models that can read images.
            language_model_only=True,
            **settings["engine"],
        )
        self.sampling_params = SamplingParams(**settings["sampling"])
        self.chat_template_kwargs = settings["chat_template_kwargs"] or None

    def format_inputs(
        self,
        input_texts: list[str],
        system_prompts: list[str],
    ) -> list[list[dict[str, str]]]:
        """Convert parallel input/system prompt lists into chat message lists."""
        messages_batch = [
            self.apply_chat_template(input_text, sys_prompt)
            for input_text, sys_prompt in zip(input_texts, system_prompts)
        ]
        return messages_batch

    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
    ) -> list[list[str]]:
        """Generate ``num_generations`` responses per input in one vLLM call."""
        inputs = self.format_inputs(input_texts, system_prompts)

        outputs = self.llm.chat(
            inputs,
            sampling_params=self.sampling_params,
            chat_template_kwargs=self.chat_template_kwargs,
        )
        # outputs has this format: outputs[j].output.outputs[i].text
        outputs = [
            [output.text for output in generation.outputs] for generation in outputs
        ]

        return outputs


class OpenAIModel(Model):
    """OpenAI text generation with synchronous and Batch API modes."""

    def __init__(
        self,
        model_name_or_path: str,
        api_key: str,
        config: Optional[dict] = None,
        job_id: str | None = None,
    ):
        """
        Args:
            model_name_or_path: OpenAI model name, e.g. ``gpt-4.1``.
            api_key: OpenAI API key.
            config: Optional config; ``openai_batch_state_path`` sets where
                batch state files are stored (env: OPENAI_BATCH_STATE_PATH).
            job_id: Identifies a batch between submit and retrieve
                (env: OPENAI_BATCH_JOB_ID; defaults to a timestamp).
        """
        super().__init__(model_name_or_path)
        self.openai_client = OpenAI(api_key=api_key)
        config = config or {}

        self.job_id = (
            job_id or os.getenv("OPENAI_BATCH_JOB_ID") or time.strftime("%Y%m%d_%H%M%S")
        )
        configured_state_path = os.getenv("OPENAI_BATCH_STATE_PATH") or config.get(
            "openai_batch_state_path"
        )
        if configured_state_path:
            state_path = Path(configured_state_path)
            if state_path.suffix:
                self.state_path = state_path.with_name(
                    f"{state_path.stem}_{self.job_id}{state_path.suffix}"
                )
            else:
                self.state_path = state_path / f"openai_batch_{self.job_id}.json"
        else:
            self.state_path = Path("debug/openai_batches") / (
                f"openai_batch_{self.job_id}.json"
            )

    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
        num_generations: int = 1,
        **kwargs,
    ) -> list[list[str]]:
        """
        Generate responses, either synchronously or via the Batch API.

        Args:
            system_prompts: One system prompt per input.
            input_texts: The user messages.
            num_generations: Responses per input (synchronous mode only).
            **kwargs: ``use_batch_api`` (bool), ``batch_mode``
                (``"submit"``/``"retrieve"``, default from OPENAI_BATCH_MODE),
                ``custom_ids``, ``max_output_tokens``.

        Returns:
            Responses per input; ``[]`` after submitting a batch.
        """
        if len(system_prompts) != len(input_texts):
            raise ValueError(
                "system_prompts and input_texts must have the same length."
            )

        if kwargs.get("use_batch_api", False):
            mode = kwargs.get(
                "batch_mode", os.getenv("OPENAI_BATCH_MODE", "submit")
            ).lower()
            if mode == "submit":
                custom_ids = kwargs.get("custom_ids")
                self.submit_batch(
                    system_prompts,
                    input_texts,
                    custom_ids=custom_ids,
                    max_output_tokens=kwargs.get(
                        "max_output_tokens", MAX_OUTPUT_TOKENS
                    ),
                )
                # Batch results are not available at submission time.
                return []
            if mode == "retrieve":
                return self.retrieve_batch()
            raise ValueError(
                "batch_mode must be 'submit' or 'retrieve'. "
                "Set OPENAI_BATCH_MODE or pass batch_mode explicitly."
            )

        responses = []
        for input_text, system_prompt in zip(input_texts, system_prompts):
            message = self.apply_chat_template(input_text, system_prompt)
            response_batch = []
            for _ in range(num_generations):
                response = self.openai_client.responses.create(
                    model=self.model_name_or_path,
                    input=message,
                    max_output_tokens=kwargs.get(
                        "max_output_tokens", MAX_OUTPUT_TOKENS
                    ),
                )
                response_batch.append(response.output_text)
            responses.append(response_batch)

        if kwargs.get("additional_information", True) and responses:
            self.exact_model = response.model
        return responses

    def submit_batch(
        self,
        system_prompts: list[str],
        input_texts: list[str],
        custom_ids: Optional[list[str]] = None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> str:
        """Submit one Responses API batch request per input and save its state."""
        if len(system_prompts) != len(input_texts):
            raise ValueError(
                "system_prompts and input_texts must have the same length."
            )
        if not input_texts:
            raise ValueError("Cannot submit an empty OpenAI batch.")

        if custom_ids is None:
            custom_ids = [f"{self.job_id}-{i}" for i in range(len(input_texts))]
        if len(custom_ids) != len(input_texts):
            raise ValueError("custom_ids must have one ID per input.")
        if len(set(custom_ids)) != len(custom_ids):
            raise ValueError("custom_ids must be unique within a batch.")

        jsonl_path = self.state_path.with_suffix(".input.jsonl")
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        with jsonl_path.open("w", encoding="utf-8") as file:
            for custom_id, system_prompt, input_text in zip(
                custom_ids, system_prompts, input_texts
            ):
                body = {
                    "model": self.model_name_or_path,
                    "input": self.apply_chat_template(input_text, system_prompt),
                    "max_output_tokens": max_output_tokens,
                }
                record = {
                    "custom_id": str(custom_id),
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": body,
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        with jsonl_path.open("rb") as file:
            uploaded_file = self.openai_client.files.create(
                file=file,
                purpose="batch",
            )

        batch = self.openai_client.batches.create(
            input_file_id=uploaded_file.id,
            endpoint="/v1/responses",
            completion_window="24h",
        )

        state = {
            "job_id": self.job_id,
            "batch_id": batch.id,
            "input_file_id": uploaded_file.id,
            "custom_ids": [str(item) for item in custom_ids],
            "num_inputs": len(input_texts),
            "model": self.model_name_or_path,
            "state_path": str(self.state_path),
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.open("w", encoding="utf-8") as file:
            json.dump(state, file, indent=2)

        logger.info(
            "Submitted OpenAI batch %s with %d requests. State: %s",
            batch.id,
            len(input_texts),
            self.state_path,
        )
        return batch.id

    def retrieve_batch(self) -> list[list[str]]:
        """Retrieve a completed batch and return outputs in original input order."""
        if not self.state_path.exists():
            raise FileNotFoundError(
                f"OpenAI batch state file not found: {self.state_path}. "
                "Use the same OPENAI_BATCH_JOB_ID (or job_id) as submission."
            )

        with self.state_path.open("r", encoding="utf-8") as file:
            state = json.load(file)

        batch = self.openai_client.batches.retrieve(state["batch_id"])
        if batch.status != "completed":
            raise RuntimeError(
                f"OpenAI batch {batch.id} is not complete. "
                f"Current status: {batch.status}"
            )
        if not batch.output_file_id:
            raise RuntimeError(
                f"OpenAI batch {batch.id} completed without an output file."
            )

        content = self.openai_client.files.content(batch.output_file_id)
        output_text = content.text
        results_by_id: dict[str, str] = {}

        for line in output_text.splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            custom_id = record["custom_id"]
            response_body = (record.get("response") or {}).get("body") or {}
            error = record.get("error")
            if error:
                raise RuntimeError(f"OpenAI batch request {custom_id} failed: {error}")
            results_by_id[custom_id] = self._extract_response_text(response_body)

        missing_ids = [
            custom_id
            for custom_id in state["custom_ids"]
            if custom_id not in results_by_id
        ]
        if missing_ids:
            raise RuntimeError(
                "OpenAI batch output is missing results for: "
                + ", ".join(missing_ids[:10])
            )

        outputs = [[results_by_id[custom_id]] for custom_id in state["custom_ids"]]

        results_path = self.state_path.with_suffix(".results.jsonl")
        with results_path.open("w", encoding="utf-8") as file:
            for custom_id, response in zip(state["custom_ids"], outputs):
                file.write(
                    json.dumps(
                        {"custom_id": custom_id, "response": response[0]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        logger.info("Saved OpenAI batch results to %s", results_path)
        return outputs

    @staticmethod
    def _extract_response_text(body: dict[str, Any]) -> str:
        """Extract text from a raw Responses API batch response body."""
        if body.get("output_text"):
            return body["output_text"].strip()

        text_parts = []
        for item in body.get("output", []):
            for content_item in item.get("content", []):
                if content_item.get("type") == "output_text":
                    text_parts.append(content_item.get("text", ""))

        text = "".join(text_parts).strip()
        if not text:
            raise RuntimeError(
                "The batch response did not contain output text. "
                f"Response status: {body.get('status', 'unknown')}"
            )
        return text


class GeminiModel(Model):
    """Gemini via the Google GenAI API, one synchronous request per generation."""

    def __init__(self, model_name_or_path: str, api_key: str):
        """Create a Google GenAI client with ``api_key``."""
        super().__init__(model_name_or_path)
        if genai is None or types is None:
            raise ImportError(
                "Google GenAI SDK is required but not installed. Please `pip install google-genai`."
            )
        self.client = genai.Client(api_key=api_key)

    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
        num_generations: int = 1,
        **kwargs,
    ) -> list[list[str]]:
        """Generate ``num_generations`` responses per input (``max_output_tokens`` via kwargs)."""
        responses = []
        for input_text, system_prompt in zip(input_texts, system_prompts):
            if system_prompt:
                config = types.GenerateContentConfig(
                    max_output_tokens=kwargs.get(
                        "max_output_tokens", MAX_OUTPUT_TOKENS
                    ),
                    system_instruction=system_prompt,
                )
            else:
                config = types.GenerateContentConfig(
                    max_output_tokens=kwargs.get(
                        "max_output_tokens", MAX_OUTPUT_TOKENS
                    ),
                )

            response_batch = []
            for _ in range(num_generations):
                response = self.client.models.generate_content(
                    model=self.model_name_or_path, contents=input_text, config=config
                )
                response_batch.append(response.text)
            responses.append(response_batch)

        return responses


def anthropic_client(config: dict):
    """
    An Anthropic client with the key from ANTHROPIC_API_KEY or config.yml.

    Without a key, the client uses the profile of ``ant auth login``.
    """
    if anthropic is None:
        raise ImportError("The anthropic package is required: uv sync")
    key = config_value(config, "anthropic_api_key", "ANTHROPIC_API_KEY")
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def claude_message_text(message: object) -> str:
    """
    The text of a Claude message: all text blocks joined, thinking blocks skipped.

    A refusal (``stop_reason == "refusal"``) counts as no answer and gives ``""``.
    """
    stop_reason = getattr(message, "stop_reason", None)
    if stop_reason == "refusal":
        logger.warning("Claude declined a request (stop_reason refusal).")
        return ""
    if stop_reason == "max_tokens":
        logger.warning("A Claude answer was cut off at max_tokens.")
    texts = [
        getattr(block, "text", "")
        for block in getattr(message, "content", [])
        if getattr(block, "type", None) == "text"
    ]
    return "\n".join(filter(None, texts)).strip()


class ClaudeModel(Model):
    """Claude via the Anthropic Messages API, one synchronous request per generation."""

    def __init__(self, model_name_or_path: str, config: dict):
        """Create an Anthropic client (see :func:`anthropic_client`)."""
        super().__init__(model_name_or_path)
        self.claude_client = anthropic_client(config)

    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
        num_generations: int = 1,
        **kwargs,
    ) -> list[list[str]]:
        """Generate ``num_generations`` responses per input. For batches use AnthropicBatchModel."""
        if kwargs.get("use_batch_api", False):
            raise NotImplementedError(
                "Batch API is not implemented for Claude models yet."
            )
        else:
            responses = []
            for input_text, system_prompt in zip(input_texts, system_prompts):
                message = self.apply_chat_template(input_text)
                response_batch = []
                for _ in range(num_generations):
                    response = self.claude_client.messages.create(
                        model=self.model_name_or_path,
                        system=system_prompt,
                        messages=message,  # type: ignore
                        max_tokens=kwargs.get("max_output_tokens", MAX_OUTPUT_TOKENS),
                    )
                    response_batch.append(claude_message_text(response))
                responses.append(response_batch)

            return responses


class RandomAnswer(Model):
    """
    Debug judge that answers "Answer1", "Answer2" or "Tie" at random.

    Use it (``judge_model_name: "RandomAnswer"``) to test the judging pipeline
    without a GPU or API credits.
    """

    def __init__(self):
        """Create the debug judge."""
        super().__init__("random_choice_model")

    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
        num_generations: int = 1,
        **kwargs,
    ) -> list[list[str]]:
        """Return ``num_generations`` random verdicts per input."""
        return [
            [
                random.choice(["Answer1", "Answer2", "Tie"])
                for _ in range(num_generations)
            ]
            for _ in input_texts
        ]


class GeminiBatchModel(Model):
    """
    Gemini via Vertex AI batch prediction (submit now, retrieve later).

    Requests are written as JSONL, uploaded to a GCS bucket and submitted as
    one or more batch jobs (sharded by GEMINI_MAX_REQUESTS_PER_JOB). The job
    names and request order are stored in a local state file named after
    ``job_id``, so a later run in ``retrieve`` mode can collect the results.

    Settings come from the environment first, then config.yml:
    GEMINI_PROJECT / gemini_project_id, GEMINI_LOCATION / gemini_location,
    GEMINI_INPUT_BUCKET / gemini_input_bucket, GEMINI_OUTPUT_BUCKET /
    gemini_output_bucket, and GEMINI_BATCH_STATE_PATH /
    GEMINI_BATCH_RESULTS_PATH for local files.
    """

    def __init__(
        self,
        model_name_or_path: str,
        config: dict,
        tasks: dict,
        job_id: str | None = None,
    ):
        """
        Args:
            model_name_or_path: Gemini model name, e.g. ``gemini-2.5-flash``.
            config: The loaded config.yml.
            tasks: Standard tasks file content (generation and sampling parameters).
            job_id: Must be the same for submit and retrieve.
        """
        super().__init__(model_name_or_path)
        if genai is None or types is None:
            raise ImportError(
                "Google GenAI SDK is required but not installed. Please `pip install google-genai google-cloud-storage`."
            )
        if storage is None:
            raise ImportError(
                "google-cloud-storage is required for Gemini batch handling. Please `pip install google-cloud-storage`."
            )

        self.tasks = tasks
        self.mode = os.getenv("GEMINI_MODE", "submit").lower()
        if self.mode not in {"submit", "retrieve"}:
            raise ValueError("GEMINI_MODE must be either 'submit' or 'retrieve'.")

        self.num_generations = max(
            1, tasks.get("model_parameters", {}).get("num_generations", 1)
        )
        self.max_tokens = tasks.get("model_parameters", {}).get(
            "max_output_tokens", MAX_OUTPUT_TOKENS
        )
        self.sampling_parameters = tasks.get("sampling_parameters", {})

        self.project = self._resolve_project_id(config)
        self.location = self._resolve_location(config)
        self.input_bucket = self._resolve_bucket(config, "input")
        self.output_bucket = self._resolve_bucket(
            config, "output", default=self.input_bucket
        )
        self.request_prefix = self._resolve_prefix(
            config, "requests", default="gemini-batch-requests"
        )
        self.output_prefix = self._resolve_prefix(
            config, "output", default="gemini-batch-output"
        )
        self.max_requests_per_job = int(
            os.getenv("GEMINI_MAX_REQUESTS_PER_JOB", "150000")
        )

        self.client = genai.Client(
            vertexai=True, project=self.project, location=self.location
        )
        self.storage_client = storage.Client(project=self.project)

        self.job_id = job_id or time.strftime("%Y%m%d_%H%M%S")
        self.state_path = self._resolve_state_path(config, self.job_id)
        self.results_path = self._resolve_results_path(config, self.job_id)
        self.working_dir = self.state_path.parent
        self.working_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
    ) -> list[list[str]]:
        """Submit (returns ``[]``) or retrieve, depending on ``self.mode``."""
        if self.mode == "submit":
            self.submit_batch(system_prompts, input_texts)
            return []
        return self.retrieve_batch()

    def submit_batch(self, system_prompts: list[str], input_texts: list[str]) -> None:
        """Upload requests to GCS, start the batch job(s) and save the state file."""
        self._submit_batch(system_prompts, input_texts)

    def retrieve_batch(self) -> list[list[str]]:
        """Collect results of finished batch jobs, in original input order."""
        return self._retrieve_batch()

    def _submit_batch(self, system_prompts: list[str], input_texts: list[str]) -> None:
        """Build, shard, upload and submit the requests; save job metadata to the state file."""
        if len(system_prompts) != len(input_texts):
            raise ValueError(
                "system_prompts and input_texts must have the same length."
            )

        requests_batch = self._build_requests(system_prompts, input_texts)
        if not requests_batch:
            raise ValueError("No requests to submit to Gemini batch API.")

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        jobs: list[dict[str, Any]] = []
        start_index = 0

        for shard_index, shard in enumerate(self._shard_requests(requests_batch)):
            local_path = self._write_request_file(shard, timestamp, shard_index)
            gcs_input_uri = self._upload_to_gcs(
                local_path, self.input_bucket, self.request_prefix
            )
            gcs_output_prefix = f"gs://{self.output_bucket}/{self.output_prefix}/batch_{timestamp}_{shard_index}"

            job = self.client.batches.create(
                model=self.model_name_or_path,
                src=gcs_input_uri,
                config=types.CreateBatchJobConfig(dest=gcs_output_prefix),
            )

            jobs.append(
                {
                    "name": job.name,
                    "src": gcs_input_uri,
                    "dest": gcs_output_prefix,
                    "start_index": start_index,
                    "num_requests": len(shard),
                }
            )
            start_index += len(shard)

        state_payload = {
            "job_id": self.job_id,
            "jobs": jobs,
            "num_inputs": len(input_texts),
            "num_generations": self.num_generations,
            "results_path": str(self.results_path),
            "request_id_order": getattr(self, "request_id_order", []),
        }
        self._write_state(state_payload)
        logger.info("Submitted %d Gemini batch job(s).", len(jobs))

    def _retrieve_batch(self) -> list[list[str]]:
        """Download predictions of all jobs and map them back to input positions via their custom IDs."""
        state = self._load_state()
        request_id_order: list[str] = state.get("request_id_order", [])
        outputs: list[list[str]] = [[] for _ in range(state["num_inputs"])]

        # If no custom ids are present, fall back to positional mapping with offset
        use_custom_ids = bool(request_id_order)
        next_positional_index = 0

        for job_meta in sorted(state["jobs"], key=lambda j: j.get("start_index", 0)):
            job = self.client.batches.get(name=job_meta["name"])
            if job.state in {
                "JOB_STATE_PENDING",
                "JOB_STATE_QUEUED",
                "JOB_STATE_RUNNING",
            }:
                raise RuntimeError(
                    f"Batch {job_meta['name']} is not ready yet. Current state: {job.state}"
                )
            if job.state != "JOB_STATE_SUCCEEDED":
                raise RuntimeError(
                    f"Batch {job_meta['name']} failed with error: {job.error}"
                )

            prediction_files = self._find_prediction_files(job_meta["dest"])
            if not prediction_files:
                raise RuntimeError(
                    f"No prediction files found for job {job_meta['name']} at {job_meta['dest']}"
                )

            for uri in prediction_files:
                records = self._read_jsonl_from_gcs(uri)
                for record in records:
                    custom_id = (
                        record.get("customId")
                        or record.get("custom_id")
                        or record.get("id")
                        or record.get("requestId")
                    )
                    if use_custom_ids and custom_id in request_id_order:
                        target_index = request_id_order.index(custom_id)
                    else:
                        target_index = next_positional_index
                        next_positional_index += 1

                    if target_index >= len(outputs):
                        raise RuntimeError(
                            f"Target index {target_index} out of range for outputs of size {len(outputs)}"
                        )
                    outputs[target_index] = self._extract_candidates(record)

        self._write_results_file(state.get("jobs", []), outputs)
        return outputs

    def _build_requests(
        self, system_prompts: list[str], input_texts: list[str]
    ) -> list[dict[str, Any]]:
        """Build one Vertex AI batch request per input and remember the custom ID order."""
        requests_batch = []
        self.request_id_order: list[str] = []
        for idx, (sys_prompt, input_text) in enumerate(
            zip(system_prompts, input_texts)
        ):
            request = {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": input_text}],
                    }
                ]
            }
            if sys_prompt:
                request["systemInstruction"] = {"parts": [{"text": sys_prompt}]}

            generation_config = self._build_generation_config()
            if generation_config:
                request["generationConfig"] = generation_config

            custom_id = f"{self.job_id}-{idx}"
            self.request_id_order.append(custom_id)
            requests_batch.append({"customId": custom_id, "request": request})

        return requests_batch

    def _build_generation_config(self) -> dict[str, Any]:
        """Translate tasks parameters into a Gemini ``generationConfig`` dict."""
        config: dict[str, Any] = {
            "maxOutputTokens": self.max_tokens,
            "candidateCount": self.num_generations,
        }

        temperature = self.sampling_parameters.get("temperature")
        top_p = self.sampling_parameters.get("top_p")
        top_k = self.sampling_parameters.get("top_k")

        if temperature is not None:
            config["temperature"] = temperature
        if top_p is not None:
            config["topP"] = top_p
        if top_k is not None:
            config["topK"] = top_k

        return {k: v for k, v in config.items() if v is not None}

    def _shard_requests(
        self, requests_batch: list[dict[str, Any]]
    ) -> list[list[dict[str, Any]]]:
        """Split requests into chunks of at most ``max_requests_per_job``."""
        if self.max_requests_per_job <= 0:
            return [requests_batch]
        return [
            requests_batch[i : i + self.max_requests_per_job]
            for i in range(0, len(requests_batch), self.max_requests_per_job)
        ]

    def _write_request_file(
        self, shard: list[dict[str, Any]], timestamp: str, shard_index: int
    ) -> Path:
        """Write one shard of requests as JSONL into the working directory."""
        filename = f"gemini_batch_{timestamp}_{shard_index}.jsonl"
        local_path = self.working_dir / filename
        with local_path.open("w", encoding="utf-8") as file:
            for record in shard:
                file.write(json.dumps(record))
                file.write("\n")
        return local_path

    def _upload_to_gcs(self, local_path: Path, bucket_name: str, prefix: str) -> str:
        """Upload a local file to ``gs://<bucket_name>/<prefix>/`` and return its URI."""
        bucket = self.storage_client.bucket(bucket_name)
        object_name = f"{prefix.rstrip('/')}/{local_path.name}"
        blob = bucket.blob(object_name)
        blob.upload_from_filename(str(local_path))
        return f"gs://{bucket_name}/{object_name}"

    def _find_prediction_files(self, dest_uri: str) -> list[str]:
        """List all ``predictions.jsonl`` files below a GCS output prefix."""
        bucket_name, prefix = self._split_gcs_uri(dest_uri)
        bucket = self.storage_client.bucket(bucket_name)
        blobs = sorted(
            (
                blob
                for blob in bucket.list_blobs(prefix=prefix)
                if blob.name.endswith("predictions.jsonl")
            ),
            key=lambda b: b.name,
        )
        return [f"gs://{bucket_name}/{blob.name}" for blob in blobs]

    def _read_jsonl_from_gcs(self, uri: str) -> list[dict[str, Any]]:
        """Download a JSONL file from GCS and parse it."""
        bucket_name, blob_name = self._split_gcs_uri(uri)
        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        data = blob.download_as_text(encoding="utf-8")
        return [json.loads(line) for line in data.splitlines() if line.strip()]

    def _extract_candidates(self, record: dict[str, Any]) -> list[str]:
        """Return the text of every candidate in a prediction record."""
        response = record.get("response") or {}
        candidates = response.get("candidates") or []
        outputs: list[str] = []
        for candidate in candidates:
            content = candidate.get("content") or {}
            parts = content.get("parts") or []
            texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
            outputs.append("".join(texts).strip())
        return outputs

    def _write_state(self, payload: dict[str, Any]) -> None:
        """Save the batch state file."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

    def _load_state(self) -> dict[str, Any]:
        """Load the batch state file written at submission."""
        if not self.state_path.exists():
            raise FileNotFoundError(
                f"Gemini batch state file not found at {self.state_path}. Submit a batch first."
            )
        with self.state_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _write_results_file(
        self, jobs: list[dict[str, Any]], outputs: list[list[str]]
    ) -> None:
        """Save the retrieved outputs next to the state file."""
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "jobs": jobs,
            "outputs": outputs,
            "request_id_order": getattr(self, "request_id_order", []),
        }
        with self.results_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        logger.info("Saved Gemini batch results to %s", self.results_path)

    def _resolve_project_id(self, config: dict) -> str:
        """GCP project from GEMINI_PROJECT, config ``gemini_project_id`` or GOOGLE_CLOUD_PROJECT."""
        project = (
            os.getenv("GEMINI_PROJECT")
            or config.get("gemini_project_id")
            or os.getenv("GOOGLE_CLOUD_PROJECT")
        )
        if not project:
            raise ValueError(
                "Gemini batch requires a GCP project ID. Set GEMINI_PROJECT or gemini_project_id in config."
            )
        return project

    def _resolve_location(self, config: dict) -> str:
        """Vertex AI region from GEMINI_LOCATION or config (default us-central1)."""
        return (
            os.getenv("GEMINI_LOCATION")
            or config.get("gemini_location")
            or "us-central1"
        )

    def _resolve_bucket(
        self, config: dict, kind: str, default: str | None = None
    ) -> str:
        """GCS bucket name for ``kind`` ("input"/"output") from env or config."""
        env_key = f"GEMINI_{kind.upper()}_BUCKET"
        bucket = os.getenv(env_key) or config.get(f"gemini_{kind}_bucket") or default
        if not bucket:
            raise ValueError(
                f"Gemini batch requires a {kind} bucket. Set {env_key} or gemini_{kind}_bucket in config."
            )
        return bucket.replace("gs://", "").strip("/")

    def _resolve_prefix(self, config: dict, kind: str, default: str) -> str:
        """GCS object prefix for ``kind`` from env or config."""
        env_key = f"GEMINI_{kind.upper()}_PREFIX"
        return (
            os.getenv(env_key) or config.get(f"gemini_{kind}_prefix") or default
        ).strip("/")

    def _resolve_state_path(self, config: dict, job_id: str) -> Path:
        """Local state file path, made unique per ``job_id``."""
        path = os.getenv("GEMINI_BATCH_STATE_PATH") or config.get(
            "gemini_batch_state_path"
        )
        if not path:
            path = os.path.join("debug", "gemini_batches", f"batch_state_{job_id}.json")
            state_path = Path(path)
        else:
            state_path = Path(path)
            if state_path.suffix:
                state_path = state_path.with_name(
                    state_path.stem + f"_{job_id}" + state_path.suffix
                )
            else:
                state_path = state_path / f"batch_state_{job_id}.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        return state_path

    def _resolve_results_path(self, config: dict, job_id: str) -> Path:
        """Local results file path, made unique per ``job_id``."""
        path = os.getenv("GEMINI_BATCH_RESULTS_PATH") or config.get(
            "gemini_batch_results_path"
        )
        if not path:
            return self._resolve_state_path(config, job_id).with_suffix(".results.json")
        results_path = Path(path)
        if results_path.suffix:
            results_path = results_path.with_name(
                results_path.stem + f"_{job_id}" + results_path.suffix
            )
        else:
            results_path = results_path / f"batch_results_{job_id}.json"
        return results_path

    def _split_gcs_uri(self, uri: str) -> tuple[str, str]:
        """Split ``gs://bucket/path`` into ``(bucket, path)``."""
        if not uri.startswith("gs://"):
            raise ValueError(f"Expected GCS URI, got {uri}")
        without_scheme = uri[len("gs://") :]
        parts = without_scheme.split("/", 1)
        bucket = parts[0]
        blob = parts[1] if len(parts) > 1 else ""
        return bucket, blob


class AnthropicBatchModel(Model):
    """
    Claude via the Anthropic Message Batches API (submit now, retrieve later).

    Each input is sent ``num_generations`` times as separate requests. The
    batch ID and the requests are stored in a local state file named after
    ``job_id``. Paths can be set with ANTHROPIC_BATCH_STATE_PATH /
    ANTHROPIC_BATCH_RESULTS_PATH (or the matching config.yml keys).

    The tasks file's ``anthropic_parameters`` are added to every request,
    e.g. ``{"output_config": {"effort": "low"}}``. Sampling parameters are
    only sent if set: current Claude models reject them.
    """

    def __init__(
        self,
        model_name_or_path: str,
        config: dict,
        tasks: dict,
        job_id: str | None = None,
    ):
        """
        Args:
            model_name_or_path: Claude model name.
            config: The loaded config.yml (``anthropic_api_key``; without a
                key the ``ant auth login`` profile is used).
            tasks: Standard tasks file content (generation and request parameters).
            job_id: Must be the same for submit and retrieve.
        """
        super().__init__(model_name_or_path)
        self.client = anthropic_client(config)
        self.tasks = tasks
        self.request_parameters = _without_comments(
            tasks.get("anthropic_parameters", {})
        )
        self.mode = os.getenv("ANTHROPIC_MODE", "submit").lower()
        if self.mode not in {"submit", "retrieve"}:
            raise ValueError("ANTHROPIC_MODE must be either 'submit' or 'retrieve'.")

        self.num_generations = max(
            1, tasks.get("model_parameters", {}).get("num_generations", 1)
        )
        self.max_tokens = tasks.get("model_parameters", {}).get(
            "max_output_tokens", MAX_OUTPUT_TOKENS
        )
        self.sampling_parameters = tasks.get("sampling_parameters", {})
        self.job_id = job_id or time.strftime("%Y%m%d_%H%M%S")
        self.state_path = self._resolve_state_path(config, self.job_id)
        self.results_path = self._resolve_results_path(config, self.job_id)

    def generate(
        self,
        system_prompts: list[str],
        input_texts: list[str],
    ) -> list[list[str]]:
        """Submit (returns ``[]``) or retrieve, depending on ``self.mode``."""
        if self.mode == "submit":
            self.submit_batch(system_prompts, input_texts)
            return []
        return self.retrieve_batch()

    def submit_batch(self, system_prompts: list[str], input_texts: list[str]) -> None:
        """Submit one request per (input, generation) and save the state file."""
        self._submit_batch(system_prompts, input_texts)

    def retrieve_batch(self) -> list[list[str]] | None:
        """Collect results of a finished batch in input order, or None if it is still running."""
        return self._retrieve_batch()

    def format_inputs(
        self,
        input_texts: list[str],
        system_prompts: list[str],
    ) -> list[list[dict[str, str]]]:
        """Convert parallel input/system prompt lists into chat message lists."""
        return [
            self.apply_chat_template(input_text, sys_prompt)
            for input_text, sys_prompt in zip(input_texts, system_prompts)
        ]

    def _submit_batch(self, system_prompts: list[str], input_texts: list[str]) -> None:
        """Create the message batch and save its ID and request mapping."""
        requests, request_metadata = self._build_requests(system_prompts, input_texts)
        if not requests:
            raise ValueError("No requests to submit to Anthropic.")

        batch = self.client.messages.batches.create(requests=requests)
        state_payload = {
            "job_id": self.job_id,
            "batch_id": batch.id,
            "requests": request_metadata,
            "num_inputs": len(input_texts),
            "num_generations": self.num_generations,
            "results_path": str(self.results_path),
        }
        self._write_state(state_payload)
        logger.info(
            "Submitted Anthropic batch %s with %d requests.", batch.id, len(requests)
        )

    def _retrieve_batch(self) -> list[list[str]] | None:
        """
        Collect the results of a finished batch, or return None if it is still running.

        Requests that errored, expired or were canceled are retried once
        synchronously (at normal prices). Refusals count as no answer.

        Raises:
            RuntimeError: If a retried request fails again.
        """
        state = self._load_state()
        batch_id = state["batch_id"]

        batch = self.client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            counts = batch.request_counts
            logger.info(
                "Batch %s is %s: %d processing, %d succeeded.",
                batch_id,
                batch.processing_status,
                counts.processing,
                counts.succeeded,
            )
            return None

        results = {
            item.custom_id: item.result
            for item in self.client.messages.batches.results(batch_id)
        }
        outputs: list[list[str]] = [[] for _ in range(state["num_inputs"])]

        for request_info in state["requests"]:
            custom_id = request_info["custom_id"]
            result = results.get(custom_id)
            result_type = getattr(result, "type", "missing")
            if result_type == "succeeded":
                text = claude_message_text(result.message)
            else:
                logger.warning(
                    "Request %s in batch %s: %s; retrying it synchronously.",
                    custom_id,
                    batch_id,
                    result_type,
                )
                if "params" not in request_info:
                    raise RuntimeError(
                        f"Request {custom_id} of batch {batch_id} failed ({result_type}) "
                        "and its state file has no parameters to retry it."
                    )
                try:
                    message = self.client.messages.create(**request_info["params"])
                except anthropic.AnthropicError as exc:
                    raise RuntimeError(
                        f"Request {custom_id} of batch {batch_id} failed ({result_type}) "
                        f"and its retry failed too: {exc}"
                    ) from exc
                text = claude_message_text(message)
            outputs[request_info["input_index"]].append(text)

        self._write_results_file(batch_id, outputs)
        return outputs

    def _build_requests(
        self,
        system_prompts: list[str],
        input_texts: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, int | str]]]:
        """
        Build ``num_generations`` requests per input with custom IDs ``<input>-<generation>``.

        The metadata keeps each request's parameters, so failed requests can be
        retried when the results are retrieved.
        """
        messages_batch = self.format_inputs(input_texts, system_prompts)
        requests = []
        request_metadata = []

        for input_index, messages in enumerate(messages_batch):
            for generation_index in range(self.num_generations):
                custom_id = f"{input_index}-{generation_index}"
                params = self._convert_messages_to_params(messages)
                requests.append({"custom_id": custom_id, "params": params})
                request_metadata.append(
                    {
                        "custom_id": custom_id,
                        "input_index": input_index,
                        "generation_index": generation_index,
                        "params": params,
                    }
                )

        return requests, request_metadata

    def _convert_messages_to_params(
        self, messages: list[dict[str, str]]
    ) -> dict[str, object]:
        """Convert OpenAI-style messages to Messages API params (system prompt separate)."""
        system_segments: list[str] = []
        conversation: list[dict[str, object]] = []

        for message in messages:
            role = message.get("role", "")
            content = message.get("content", "") or ""
            if role == "system":
                if content:
                    system_segments.append(content)
                continue

            conversation.append(
                {
                    "role": role,
                    "content": [
                        {
                            "type": "text",
                            "text": content,
                        }
                    ],
                }
            )

        if not conversation:
            raise ValueError(
                "Anthropic requests require at least one non-system message."
            )

        params: dict[str, object] = {
            "model": self.model_name_or_path,
            "max_tokens": self.max_tokens,
            "messages": conversation,
        }

        if system_segments:
            params["system"] = "\n\n".join(
                segment for segment in system_segments if segment
            )

        params.update(self._filtered_sampling_parameters())
        params.update(self.request_parameters)
        return params

    def _filtered_sampling_parameters(self) -> dict[str, float]:
        """Return the sampling parameters the Messages API accepts (temperature, top_p)."""
        allowed = {"temperature", "top_p"}
        return {
            key: value
            for key, value in self.sampling_parameters.items()
            if key in allowed and value is not None
        }

    def _write_state(self, payload: dict[str, object]) -> None:
        """Save the batch state file."""
        with self.state_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)

    def _load_state(self) -> dict[str, object]:
        """Load the batch state file written at submission."""
        if not self.state_path.exists():
            raise FileNotFoundError(
                f"Anthropic batch state file not found at {self.state_path}. Submit a batch first."
            )
        with self.state_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _write_results_file(self, batch_id: str, outputs: list[list[str]]) -> None:
        """Save the retrieved outputs."""
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"batch_id": batch_id, "outputs": outputs}
        with self.results_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        logger.info(
            "Saved Anthropic batch %s results to %s", batch_id, self.results_path
        )

    def _resolve_state_path(self, config: dict, job_id: str) -> Path:
        """Local state file path, made unique per ``job_id``."""
        path = os.getenv("ANTHROPIC_BATCH_STATE_PATH") or config.get(
            "anthropic_batch_state_path"
        )
        if not path:
            path = os.path.join(
                "debug", "anthropic_batches", f"batch_state_{job_id}.json"
            )
            state_path = Path(path)
        else:
            state_path = Path(path)
            if state_path.suffix:
                state_path = state_path.with_name(
                    state_path.stem + f"_{job_id}" + state_path.suffix
                )
            else:
                state_path = state_path / f"batch_state_{job_id}.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        return state_path

    def _resolve_results_path(self, config: dict, job_id: str) -> Path:
        """Local results file path, made unique per ``job_id``."""
        path = os.getenv("ANTHROPIC_BATCH_RESULTS_PATH") or config.get(
            "anthropic_batch_results_path"
        )
        if not path:
            return self._resolve_state_path(config, job_id).with_suffix(".results.json")
        results_path = Path(path)
        if results_path.suffix:
            results_path = results_path.with_name(
                results_path.stem + f"_{job_id}" + results_path.suffix
            )
        else:
            results_path = results_path / f"batch_results_{job_id}.json"
        return results_path


def get_model(
    model_name_or_path: str,
    config: dict,
    tasks: Optional[dict] = None,
    job_id: Optional[str] = None,
) -> Model:
    """
    Create the model wrapper that matches ``model_name_or_path``.

    Args:
        model_name_or_path: Model name or Hugging Face repo ID (see module docstring).
        config: The loaded config.yml (API keys, cache_dir, batch settings).
        tasks: Standard tasks file content. When given, Gemini and Claude use
            their batch wrappers; vLLM reads its parameters from it.
        job_id: Batch job identifier (must match between submit and retrieve).

    Raises:
        ValueError: If an API key is missing or the model is not supported.
    """
    model_name = model_name_or_path.lower()

    # 1. Random model (useful for testing)
    if model_name_or_path == "RandomAnswer":
        return RandomAnswer()

    # 2. OpenAI models
    if model_name.startswith("gpt-"):
        api_key = config.get("openai_key") or os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "An OpenAI API key is required. Set 'openai_key' "
                "in the config or OPENAI_API_KEY in your environment."
            )

        return OpenAIModel(model_name_or_path, api_key, config, job_id=job_id)

    # 3. Gemini models
    if model_name.startswith("gemini"):
        if tasks:
            return GeminiBatchModel(
                model_name_or_path,
                config,
                tasks,
                job_id=job_id,
            )

        api_key = config.get("gemini_api_key") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "A Gemini API key is required. Set 'gemini_api_key' "
                "in the config or GEMINI_API_KEY in your environment."
            )
        return GeminiModel(model_name_or_path, api_key)

    # 4. Anthropic / Claude models
    if model_name.startswith("claude"):
        if tasks:
            return AnthropicBatchModel(
                model_name_or_path,
                config,
                tasks,
                job_id=job_id,
            )

        return ClaudeModel(model_name_or_path, config)

    # 5. Local model directory or zip file
    if config.get("model_zipped") or os.path.isdir(model_name_or_path):
        return vLLMModel(model_name_or_path, config, tasks)

    # 6. Hugging Face models
    token = config_value(config, "huggingface_hub_token", "HF_TOKEN")
    try:
        exists = repo_exists(model_name_or_path, repo_type="model", token=token)
    except Exception as exc:
        raise ValueError(
            f"Could not check Hugging Face model '{model_name_or_path}': {exc}"
        ) from exc
    if not exists:
        raise ValueError(
            f"Model '{model_name_or_path}' is not supported: "
            "it is neither an API model nor a Hugging Face repo."
        )
    if token:
        from huggingface_hub import login

        login(token=token)
    return vLLMModel(model_name_or_path, config, tasks)
