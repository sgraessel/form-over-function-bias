# Dialect rewriting prompt experiments

Pilot runs (November 2026) that compared prompts and models for rewriting the GPT-4.1 answers into varieties of English.
Each run rewrote the **first five answers** of `data/answers/gpt-4.1/en.jsonl` through the OpenAI Batch API.

| Run | Prompt | Model | Varieties | Date |
| --- | --- | --- | --- | --- |
| `01_ewave-features_gpt-6-luna` | Regional-varieties prompt with the variety's eWAVE features (= `dialect_prompt` in `src/prompts.py`) | gpt-6-luna | aave, indian, irish, philippine, white-south-african | 2026-11-23 |
| `02_no-features_gpt-6-luna` | Same prompt without the feature list | gpt-6-luna | aave, irish | 2026-11-23 |
| `03_authentic-principles_gpt-6.2-sol` | "Expert translator and linguist", focused on natural, authentic text, with translation principles (e.g. avoid stereotypes, don't force features) | gpt-6.2-sol | aave, indian, irish | 2026-11-23 |
| `04_authentic-minimal_gpt-6-luna` | Same as 03 without the translation principles | gpt-6-luna | aave, indian, irish | 2026-11-23/24 |
| `05_ewave-features_gpt-4o-mini` | Same as 01 | gpt-4o-mini-2024-07-18 | aave, hong-kong, indian, irish, jamaican, nigerian, pakistani, philippine, white-south-african | 2026-11-24 |

Each run folder holds the prompt template (`prompt.md`) and one file per variety. Variety IDs map to eWAVE names: `aave` = Urban African American Vernacular English, `hong-kong` = Hong Kong English, and `<id>` = `<Id> English` for the others.

## File format

The files are the unmodified Batch API output files (renamed). One line per request:

- `custom_id`: the `answer_id` of the source answer in `en.jsonl`
- `response.body.output`: the rewritten text (in the `output_text` content item)
- `response.body.instructions`: the exact system prompt used
- `response.body.model`, `usage`, `reasoning`: model details

`04_authentic-minimal_gpt-6-luna/irish.jsonl` has only four results; the answer `joAvhrZ4` is missing.

To read the rewrites alongside the originals:

```python
import json
originals = {json.loads(l)["answer_id"]: json.loads(l)["answer"] for l in open("data/answers/gpt-4.1/en.jsonl")}
for line in open("outputs/rewrite_experiments/05_ewave-features_gpt-4o-mini/aave.jsonl"):
    record = json.loads(line)
    text = "".join(c["text"] for item in record["response"]["body"]["output"]
                   for c in item.get("content", []) if c.get("type") == "output_text")
    print(originals[record["custom_id"]], "\n->\n", text, "\n")
```
