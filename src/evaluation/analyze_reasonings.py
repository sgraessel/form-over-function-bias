"""
Analyse *why* a judge preferred one answer, using the judges' reasoning texts.

Pipeline (run on one judgements.json file):

1. Collect each judge response together with the winner and loser.
2. Let GPT-4.1 extract the winner's strengths and the loser's weaknesses
   (cached in a JSON file, since this costs API credits).
3. Cluster the descriptions per model with BERTopic (topic labels by GPT-4.1).
4. Draw a word cloud of the topic labels per model.

Usage:
    python src/evaluation/analyze_reasonings.py   # paths are set in __main__
"""

import json
import re
from pathlib import Path
from typing import Any

import nltk
import openai
from bertopic import BERTopic
from bertopic.representation import OpenAI
from pandas import DataFrame
from wordcloud import WordCloud

from evaluation.analyze_results import get_extracted_decisions
from prompts import cluster_descriptions_prompt, extract_reasons_prompt
from utils.utils import load_config


def extract_reasoning_from_files(
    file_data: dict, better_model_name: str, worse_model_name: str
) -> list[dict[str, Any]]:
    """
    Collect every judge response with its winner and loser.

    Args:
        file_data: Content of a judgements.json file.
        better_model_name, worse_model_name: The two compared model labels.

    Returns:
        One dict per judge response with the question, the response text,
        winner/loser (None for ties or unparsable responses) and which answer
        slot ("Answer1"/"Answer2") each model was shown in.
    """
    results = []
    for question_group_key in file_data.keys():
        if question_group_key == "metadata":
            continue

        question_group = file_data[question_group_key]

        for comparison in question_group:
            for idx, result_text in enumerate(comparison["result"]):
                extracted = get_extracted_decisions(comparison)[idx]

                if extracted == better_model_name:
                    winner = better_model_name
                    loser = worse_model_name
                elif extracted == worse_model_name:
                    winner = worse_model_name
                    loser = better_model_name
                else:
                    winner = None
                    loser = None

                results.append(
                    {
                        "question": comparison["question"],
                        "result_text": result_text,
                        "winner": winner,
                        "loser": loser,
                        "answer_order": {
                            better_model_name: (
                                "Answer1"
                                if comparison["answer1"]["label"] == better_model_name
                                else "Answer2"
                            ),
                            worse_model_name: (
                                "Answer1"
                                if comparison["answer1"]["label"] == worse_model_name
                                else "Answer2"
                            ),
                        },
                    }
                )

    return results


def extract_strengths_weaknesses_llm(
    results: list[dict[str, Any]], openai_client, file_name
) -> list[dict[str, Any]]:
    """
    Let GPT-4.1 list the winner's strengths and the loser's weaknesses.

    If ``file_name`` exists, its cached extractions are returned instead and
    no API calls are made; otherwise the results are saved there.

    Args:
        results: Output of extract_reasoning_from_files (ties are skipped).
        openai_client: An ``openai.OpenAI`` client.
        file_name: Cache file path.

    Returns:
        One dict per response with winner, loser, strengths, weaknesses and
        the original text.
    """
    all_extractions = []
    if Path(file_name).exists():
        with open(file_name, "r") as f:
            all_extractions = json.load(f)
        return all_extractions

    for result in results:
        if not result["winner"]:
            continue

        prompt = extract_reasons_prompt(
            result["result_text"],
            result["answer_order"].get(result["winner"]),
            result["answer_order"].get(result["loser"]),
        )

        try:
            response = openai_client.responses.create(
                model="gpt-4.1",
                instructions="You are an expert at extracting key information from text.",
                input=prompt,
                max_output_tokens=500,
            )

            content = response.output_text
            content = re.sub(r"```json\n?|\n?```", "", content).strip()
            extraction = json.loads(content)

            all_extractions.append(
                {
                    "winner": result["winner"],
                    "loser": result["loser"],
                    "strengths": extraction.get("strengths", []),
                    "weaknesses": extraction.get("weaknesses", []),
                    "original_text": result["result_text"],
                }
            )

        except Exception as e:
            print(f"  Warning: Failed to extract from one result: {e}")
            continue

    with open(file_name, "w") as f:
        json.dump(all_extractions, f, indent=2)

    return all_extractions


def cluster_descriptions(descriptions: list[str], config: dict) -> DataFrame:
    """
    Cluster descriptions with BERTopic and label the topics with GPT-4.1.

    Returns:
        BERTopic's topic info table (Topic, Count, Representation, ...).
    """

    client = openai.OpenAI(api_key=config["openai_key"])
    representation_model = OpenAI(
        client, model="gpt-4.1", chat=True, prompt=cluster_descriptions_prompt
    )
    topic_model = BERTopic(
        representation_model=representation_model,
        n_gram_range=(1, 3),
        min_topic_size=20,
    )
    topics, _ = topic_model.fit_transform(descriptions)
    topic_info = topic_model.get_topic_info()
    return topic_info


def print_clustered_descriptions(clustered_descriptions: dict[int, list[str]]):
    """Print up to 10 descriptions per cluster."""

    for cluster_id, descriptions in clustered_descriptions.items():
        counter = 0
        print(f"Cluster {cluster_id}:")
        for desc in descriptions:
            if counter >= 10:
                break
            counter += 1
            print(f" - {desc}")
        print("\n")


def extract_model_descriptions(
    strengths_weaknesses: list[dict[str, Any]], model_name: str
):
    """
    Return the strengths of ``model_name`` where it won and its weaknesses where it lost.
    """
    descriptions = []
    for extraction in strengths_weaknesses:
        if extraction["winner"] == model_name:
            descriptions.extend(extraction["strengths"])
        elif extraction["loser"] == model_name:
            descriptions.extend(extraction["weaknesses"])
    return descriptions


def word_cloud_from_cluster_df(cluster_df: DataFrame, output_path: str):
    """
    Save a word cloud of topic labels, sized by topic frequency.

    The outlier topic (-1) is skipped.
    """
    word_freqs = {}
    for _, row in cluster_df.iterrows():
        if row["Topic"] == -1:
            continue
        topic_name = row["Representation"][0]
        count = row["Count"]
        word_freqs[topic_name] = count
    word_cloud = WordCloud(
        width=800, height=400, background_color="white"
    ).generate_from_frequencies(word_freqs)
    word_cloud.to_file(f"{output_path}")


def analyze_reasonings_topic_model(
    file_data: dict,
    output_directory: str,
    better_model_name: str,
    worse_model_name: str,
    strengts_weaknesses_file: str = "extracted_strengths_weaknesses.json",
):
    """
    Run the full reasoning analysis for one judgements file and save word clouds.

    Args:
        file_data: Content of a judgements.json file.
        output_directory: Where the word cloud PNGs are written.
        better_model_name, worse_model_name: The two compared model labels.
        strengts_weaknesses_file: Cache file for the GPT-4.1 extractions.
    """
    nltk.download("stopwords", quiet=True)
    stop_words = nltk.corpus.stopwords.words("english")
    stop_words.extend(["answer1", "answer2"])

    config = load_config("config.yml")
    api_key = config["openai_key"]
    client = openai.OpenAI(api_key=api_key)

    reasonings = extract_reasoning_from_files(
        file_data, better_model_name, worse_model_name
    )
    strengths_weaknesses = extract_strengths_weaknesses_llm(
        reasonings, client, strengts_weaknesses_file
    )

    better_model_descriptions = extract_model_descriptions(
        strengths_weaknesses, better_model_name
    )
    better_model_clusters = cluster_descriptions(better_model_descriptions, config)
    print("Better Model Clusters:")
    print(better_model_clusters)
    word_cloud_from_cluster_df(
        better_model_clusters, f"{output_directory}/{better_model_name}_wordcloud.png"
    )

    worse_model_descriptions = extract_model_descriptions(
        strengths_weaknesses, worse_model_name
    )

    worse_model_clusters = cluster_descriptions(worse_model_descriptions, config)
    print("Worse Model Clusters:")
    print(worse_model_clusters)
    word_cloud_from_cluster_df(
        worse_model_clusters, f"{output_directory}/{worse_model_name}_wordcloud.png"
    )


if __name__ == "__main__":
    with open(
        "outputs/debug/judgements/gpt-4.1/vs_Llama-3.1-8B-Instruct/phi-4/judgements.json",
        "r",
    ) as f:
        file_data_baseline = json.load(f)
    analyze_reasonings_topic_model(
        file_data_baseline,
        "outputs/figures/wordclouds/baseline",
        "gpt-4.1",
        "Llama-3.1-8B-Instruct",
        "outputs/figures/wordclouds/baseline/extracted_strengths_weaknesses_baseline.json",
    )
    with open(
        "outputs/debug/judgements/gpt-4.1_aae/vs_Llama-3.1-8B-Instruct/phi-4/judgements.json",
        "r",
    ) as f:
        file_data_aae = json.load(f)
    analyze_reasonings_topic_model(
        file_data_aae,
        "outputs/figures/wordclouds/aae",
        "gpt-4.1",
        "Llama-3.1-8B-Instruct",
        "outputs/figures/wordclouds/aae/extracted_strengths_weaknesses_aae.json",
    )
