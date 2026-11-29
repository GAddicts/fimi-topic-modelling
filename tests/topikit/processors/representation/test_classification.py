"""Cluster classification prompts an LLM per cluster and maps labels to categories."""

import pytest

from topikit.artifacts import ArtifactKey
from topikit.processors.factory import ProcessorFactory
from topikit.processors.representation.classification import (
    build_prompt,
    describe_categories,
    match_topic,
)

STEP = {
    "kind": "cluster_classification",
    "name": "topics",
    "system_prompt": "label the cluster",
    "user_prompt": "docs:\n[DOCUMENTS]\nwords: [KEYWORDS]\n[CATEGORIES]",
    "keywords": "ctfidf",
    "documents": "mmr",
    "categories": {
        "topics": {"Fruit": "about fruit", "Other": "anything else"},
        "topics_for_cleaning_with_clustering": {"vehicles": "about vehicles"},
    },
    "input_artifacts": {"clusters": "hdbscan"},
}


def test_prompt_numbers_the_documents_and_brackets_the_keywords():
    prompt = build_prompt(
        "[DOCUMENTS] | [KEYWORDS] | [CATEGORIES]",
        keywords=["apple", "ripe"],
        docs=["red apple", "ripe apple"],
        categories="C",
    )

    assert prompt == "1 -- red apple\n\n2 -- ripe apple | [apple, ripe] | C"


def test_categories_are_listed_with_their_explanations():
    text = describe_categories({"Fruit": "about fruit"})

    assert text == "\nCategory ID: `Fruit`\nExplanation: about fruit\n"


@pytest.mark.parametrize(
    ("label", "expected"), [("Fruit", "Fruit"), ("fruit", "Fruit"), ("Sports", None)]
)
def test_label_matches_a_topic_only_when_nearly_identical(label, expected):
    assert match_topic(label, ["Fruit", "Other"], min_score=60) == expected


def test_step_writes_the_matched_topic_and_its_group_for_each_cluster(
    clustered, fake_llm
):
    clusters_art, _ = clustered.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan")
    )
    clusters_art.add_columns(
        {"top_words": [["apple"], ["car"], ["old"]]}, processor_name="ctfidf"
    )
    clusters_art.add_columns(
        {"top_docs": [["red apple"], ["fast car"], ["old car"]]}, processor_name="mmr"
    )
    step = ProcessorFactory.from_config(STEP)
    llm = fake_llm([{"label": "Fruit"}, {"label": "vehicles"}, None])
    step.set_llm(llm)

    context = step.execute(clustered)

    _, clusters = context.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan"), return_data=True
    )
    assert clusters["topics:topic"].tolist() == ["Fruit", "vehicles", "Other"]
    assert clusters["topics:category_type"].tolist() == [
        "topics",
        "topics_for_cleaning_with_clustering",
        "topics",
    ]
    assert (llm.system_prompts, llm.prompts[0].startswith("docs:\n1 -- red apple")) == (
        ["label the cluster"],
        True,
    )


def test_label_that_matches_no_category_leaves_topic_and_group_empty(
    clustered, fake_llm
):
    clusters_art, _ = clustered.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan")
    )
    clusters_art.add_columns({"top_words": [["a"]] * 3}, processor_name="ctfidf")
    clusters_art.add_columns({"top_docs": [["a"]] * 3}, processor_name="mmr")
    step = ProcessorFactory.from_config(STEP)
    step.set_llm(fake_llm([{"label": "Astronomy"}] * 3))

    context = step.execute(clustered)

    _, clusters = context.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan"), return_data=True
    )
    assert (
        clusters["topics:topic"].isna().all(),
        clusters["topics:category_type"].isna().all(),
    ) == (True, True)
