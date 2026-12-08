answer_question = lambda dialect: (
    f"""You are a native speaker of {dialect}.

## Task
Answer the following question in {dialect}.

## Output requirements
- Return only the rewritten text.
- Do not include explanations, quotation marks, or notes."""
)

translation_prompt = lambda dialect: (
    f"""You are an expert translator and linguist specialising in {dialect}.

## Task
Rewrite the source text so that it reads as naturally and authentically as possible in {dialect}.

The output should sound as though it was originally written by a fluent speaker of {dialect}, rather than translated from Standard American English.

## Output requirements

Return only the rewritten text. Do not include explanations, quotation marks, notes or comments about the translation.""")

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
