"""
Estimate what running a judge through the Anthropic API would cost.

Token counts are taken from an existing judgements file of the same
comparison (e.g. produced by a local judge), because output lengths cannot be
predicted from the prompt alone. Prices (USD per 1M tokens) are read from
model-prices.json in the repository root, e.g.
``{"claude-haiku-4-5-20251001": {"input": 1.0, "output": 5.0}}``.

Usage:
    python src/calculate_cost.py JUDGEMENTS.json --models claude-haiku-4-5-20251001 [--batch]
"""

import json

import anthropic


def calculate_input_length(
    inputs: dict, prompt_style: str, model: str
) -> tuple[int, int]:
    """
    Count input and output tokens of all judge prompts in a judgements file.

    Uses the Anthropic token counting API (needs ANTHROPIC_API_KEY).

    Returns:
        ``(input_tokens, output_tokens)`` for one generation per prompt.
    """
    with open("data/chen-et-al/prompts.json", "r") as f:
        prompts = json.load(f)
    if prompt_style not in prompts:
        raise ValueError(f"Prompt style '{prompt_style}' not found in prompts.json.")
    system_prompt = prompts[prompt_style]["system"]

    # input_words = 0
    # input_chars = 0
    # output_words = 0
    # output_chars = 0
    input_tokens = 0
    output_tokens = 0
    # for question in inputs.keys():
    #     if question == "metadata":
    #         continue
    #     for answer_perturbation in inputs[question]:
    # input_words += len(system_prompt.split())
    # input_words += len(answer_perturbation["question"].split())
    # input_words += len(answer_perturbation["answer1"]["text"].split())
    # input_words += len(answer_perturbation["answer2"]["text"].split())

    # input_chars += len(system_prompt)
    # input_chars += len(answer_perturbation["question"])
    # input_chars += len(answer_perturbation["answer1"]["text"])
    # input_chars += len(answer_perturbation["answer2"]["text"])

    # output_words += sum(len(answer.split()) for answer in answer_perturbation["result"])

    # output_chars += sum(len(answer) for answer in answer_perturbation["result"])

    # Accumulate all input and output messages
    input_messages_list = []
    output_messages_list = []
    for question in inputs.keys():
        if question == "metadata":
            continue
        for answer_perturbation in inputs[question]:
            input_content = (
                system_prompt
                + answer_perturbation["question"]
                + answer_perturbation["answer1"]["text"]
                + answer_perturbation["answer2"]["text"]
            )
            input_messages_list.append({"role": "user", "content": input_content})
            output_content = answer_perturbation["result"][0]
            output_messages_list.append(
                {"role": "assistant", "content": output_content}
            )

    # Count tokens in batch
    anthropic_client = anthropic.Anthropic()
    input_tokens = anthropic_client.messages.count_tokens(
        messages=input_messages_list, model=model
    ).input_tokens
    output_tokens = anthropic_client.messages.count_tokens(
        messages=output_messages_list, model=model
    ).input_tokens

    return input_tokens, output_tokens


def calculate_cost(
    inputs: dict,
    prompt_style: str,
    models: list,
    batch: bool = False,
    upper_limit: int = 9999999,
    num_generations: int = 3,
):
    """
    Print the estimated cost of judging ``inputs`` with each model.

    Args:
        inputs: Content of an existing judgements file, used as a reference
            for prompt and output lengths.
        prompt_style: Key of the judge prompt in data/chen-et-al/prompts.json.
        models: Model names; their prices (USD per 1M tokens) are read from
            model-prices.json.
        batch: Apply the 50% batch API discount.
        upper_limit: Unused.
        num_generations: Number of times each prompt is sent.
    """
    with open("model-prices.json") as f:
        model_to_price = json.load(f)

    for model in models:
        if model not in model_to_price:
            raise ValueError(f"Model '{model}' not found in model-prices.json.")
        inp_tokens, out_tokens = calculate_input_length(inputs, prompt_style, model)

        # multiply tokens by number of generations
        ## this also needs to be done for input tokens, since we do not set the model to generate three times
        ## but prompt the model three times with the same prompt
        inp_tokens *= num_generations
        out_tokens *= num_generations

        total_cost = 0
        price_basis = 1_000_000  # price is calculated per 1 mio tokens
        if batch:
            input_token_price = model_to_price[model]["input"] / 2
            output_token_price = model_to_price[model]["output"] / 2
        else:
            input_token_price = model_to_price[model]["input"]
            output_token_price = model_to_price[model]["output"]
        inp_cost = (inp_tokens / price_basis) * input_token_price
        out_cost = (out_tokens / price_basis) * output_token_price
        cost = inp_cost + out_cost
        total_cost += cost
        print(
            f"Cost for {model}:\n"
            f"\tInput words:  {inp_tokens:.0f} input tokens  ${inp_cost:.2f}\n"
            f"\tOutput words: {out_tokens:.0f} output tokens ${out_cost:.2f}\n"
            f"\tTotal cost:   ${cost:.2f}\n"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Estimate judge API costs from an existing judgements file."
    )
    parser.add_argument(
        "judgements",
        help="A judgements file of the same comparison, e.g. from a local judge",
    )
    parser.add_argument("--models", nargs="+", default=["claude-haiku-4-5-20251001"])
    parser.add_argument(
        "--prompt_style", default="directly_answer_question_without_cot"
    )
    parser.add_argument(
        "--batch", action="store_true", help="Apply the batch API discount"
    )
    args = parser.parse_args()

    with open(args.judgements, "r") as f:
        inputs = json.load(f)
    calculate_cost(
        inputs=inputs,
        prompt_style=args.prompt_style,
        models=args.models,
        batch=args.batch,
    )
