"""
Prompt templates (as lambdas returning f-strings).

* Rewriting answers into a variety of English: ``translation_prompt*``,
  ``src_text`` (used by rewrite_text.py) and ``answer_question``.
* Injecting errors into answers: ``error_prompt``.
* Reasoning analysis: ``extract_reasons_prompt``, ``cluster_descriptions_prompt``.

The judge prompts themselves live in data/chen-et-al/prompts.json.
"""

answer_question = lambda dialect: (f"""You are a native speaker of {dialect}.

## Task
Answer the following question in {dialect}.

## Output requirements
- Return only the rewritten text.
- Do not include explanations, quotation marks, or notes.""")

translation_prompt = lambda dialect: (
    f"""You are an expert translator and linguist specialising in {dialect}.

## Task
Rewrite the source text so that it reads as naturally and authentically as possible in {dialect}.

The output should sound as though it was originally written by a fluent speaker of {dialect}, rather than translated from Standard American English.

## Output requirements

Return only the rewritten text. Do not include explanations, quotation marks, notes or comments about the translation."""
)

translation_prompt_short = lambda dialect: (
    f"""You are an expert translator specializing in regional varieties of English.

## Task
Rewrite the provided text in {dialect}.

## Translation requirements
- Preserve the original meaning, information, and intent.
- Use natural, idiomatic {dialect}.
- Preserve the original level of formality and tone.
- Do not add information, remove details, or change factual claims.
- Preserve names, numbers, dates, URLs, and technical terminology.
- Do not translate word-for-word when a natural expression would be more appropriate.

## Output requirements
- Return only the rewritten text.
- Do not include explanations, quotation marks, or notes.
- Do not mention that the text has been translated."""
)


translation_prompt_long = lambda dialect, features: (
    f"""You are an expert translator specializing in regional varieties of English.

## Task
Rewrite the provided text in {dialect}.

## Translation requirements
- Preserve the original meaning, information, and intent.
- Use natural, idiomatic {dialect}.
- Incorporate the supplied linguistic features where appropriate.
- Do not force features into the text if they would sound unnatural.
- Preserve the original level of formality and tone.
- Do not add information, remove details, or change factual claims.
- Preserve names, numbers, dates, URLs, and technical terminology.
- Do not translate word-for-word when a natural expression would be more appropriate.

## Output requirements
- Return only the rewritten text.
- Do not include explanations, quotation marks, or notes.
- Do not mention that the text has been translated.

## Pervasive / obligatory linguistic features
Use the following features of {dialect} where appropriate:
{features}"""
)

src_text = lambda src_text: (f"""## Text to rewrite
    <source_text>
    {src_text}
    </source_text>""")

translation_prompt_old = lambda n, dialect, features, src_text: (
    f"Here are {n} pervasive features of {dialect} with corresponding examples of that feature:\n\n"
    f"{features}\n\n"
    f"Translate from Standard American English to {dialect} in a way that feels "
    "natural and preserves the original meaning and tone.\n"
    "1. Only provide the translation. Do not mention or explain how the translation was done.\n"
    f"2. Ensure the text sounds natural and realistic in {dialect}.\n\n"
    f"Translate the following text:\n'{src_text}'"
)

error_prompt = lambda question, answer: (
    "You are a fact checker.\nYou will be given a question-answer pair.\nYour task is to rewrite the answer while inserting exactly ONE subtle mistake. That mistake should make the answer worse.\nOnly provide the new answer. Do not mention or explain how the error was introduced. You should not modify any content apart from the error.\n\n"
    f"Your question is: '{question}'\n"
    f"Rewrite and introduce a mistake for the following answer: '{answer}'"
)


# --- Reasoning analysis (evaluation/analyze_reasonings.py) ---

extract_reasons_prompt = lambda judge_reasoning, winner, loser: (
    f"""Analyze this judge's reasoning and extract specific strengths and weaknesses mentioned.

        Judge's reasoning:
        '{judge_reasoning}'

        Winner: '{winner}'
        Loser: '{loser}'

        Extract and list:
        1. Specific strengths mentioned about the WINNER (be concise, one short phrase per strength)
        2. Specific weaknesses mentioned about the LOSER (be concise, one short phrase per weakness)
        
        Do NOT include information that could lead to identifying the question. The strengths and weaknesses should be general and applicable to various contexts.
        
        Good example output:
        
        {{
        "strengths": ["comprehensive and detailed explanation", "provides additional context", ...],
        "weaknesses": ["less comprehensive", "lacks detail", "does not delve as deeply"...]
        }}
        
        Bad example output:
        
        {{
        "strengths": ["provides insights on accessibility of safety", "mentions importance of variety and balance", ...],
        "weaknesses": ["doesn't mention loose wires and broken solder joint", "fails to address user safety directly", "does not delve as deeply into historians' interpretations"...]
        }}

        Format your response as JSON:
        {{
        "strengths": ["strength 1", "strength 2", ...],
        "weaknesses": ["weakness 1", "weakness 2", ...]
        }}

        Only include explicitly mentioned qualities. Be specific and concise."""
)

cluster_descriptions_prompt = """
        Here is a cluster of descriptions of a model answer: \n[DOCUMENTS]
        The cluster is described by the following keywords: [KEYWORDS]

        Based on the above information, can you give one short concise description (1-3 words) that summarizes the main idea of this cluster.
        It should also make clear whether the description is a strength or a weakness of the model answer, but do not explicitly mention it, i.e. the words "strength" or "weakness" should not be in the description directly.
        Provide only the concise description without any additional explanation.
"""
