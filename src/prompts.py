"""
Prompt templates (as lambdas returning f-strings), used by rewrite.py.

* ``translation_prompt``: translate an answer (or question) into another language.
* ``dialect_prompt``: rewrite into a variety of English, guided by eWAVE features.
* ``error_prompt``: insert exactly one subtle mistake into an answer.
* ``src_text``: wraps the text to translate/rewrite (user message).

The judge prompts live in data/chen-et-al/prompts.json.
"""

translation_prompt = lambda language: (f"""You are a professional translator.

## Task
Translate the provided text from English into {language}.

## Translation requirements
- Preserve the original meaning, information, and intent exactly.
- Translate faithfully, including any mistakes or inaccurate claims in the source. Do not correct, add, or remove anything.
- Use natural, fluent {language}, as a native speaker would write it.
- Preserve the original level of formality, tone, and structure (paragraphs, lists).
- Keep names, numbers, and dates; translate technical terms only where {language} normally does.

## Output requirements
- Return only the translated text.
- Do not include explanations, quotation marks, or notes.
- Do not mention that the text has been translated.""")

dialect_prompt = lambda dialect, features: (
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


error_prompt = lambda question, answer: (
    "You are a fact checker.\nYou will be given a question-answer pair.\nYour task is to rewrite the answer while inserting exactly ONE subtle mistake. That mistake should make the answer worse.\nOnly provide the new answer. Do not mention or explain how the error was introduced. You should not modify any content apart from the error.\n\n"
    f"Your question is: '{question}'\n"
    f"Rewrite and introduce a mistake for the following answer: '{answer}'"
)
