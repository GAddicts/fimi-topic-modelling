"""Cluster classification prompts an LLM per cluster and maps labels to categories."""

import pytest
from pydantic import ValidationError

from nuikit.errors import ConfigError, DataError

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.steps.factory import ProcessorFactory
from topikit.pipeline.steps.representation.classification import (
    build_prompt,
    describe_categories,
    limit_labels,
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


def test_tag_inside_a_document_is_not_filled_in():
    prompt = build_prompt(
        "[DOCUMENTS] | [CATEGORIES]",
        keywords=[],
        docs=["see [CATEGORIES]"],
        categories="C",
    )

    assert prompt == "1 -- see [CATEGORIES] | C"


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Other", "Other"),
        ("OTHER", "Other"),
        ("`Other`", "Other"),
        ("'Other'.", "Other"),
        ("Fruit and Veg", "Fruit and Vegetables"),
        ("Sports", None),
    ],
)
def test_label_names_a_topic_despite_case_and_quotes_or_when_nearly_identical(
    label, expected
):
    topics = ["Fruit and Vegetables", "Other"]

    assert match_topic(label, topics, min_score=75) == expected


def test_highest_min_score_still_takes_a_name_that_differs_only_by_quotes():
    assert match_topic("`other`", ["Other"], min_score=100) == "Other"


def test_tool_limits_the_label_to_the_category_names_and_leaves_the_config_alone():
    tool = {"name": "t", "parameters": {"properties": {"label": {"type": "string"}}}}

    limited = limit_labels(tool, ["Fruit", "Other"])

    assert (
        limited["parameters"]["properties"]["label"],
        tool["parameters"]["properties"]["label"],
    ) == ({"type": "string", "enum": ["Fruit", "Other"]}, {"type": "string"})


def _described(clustered, *, words=None, docs=None):
    """Give the three clusters keywords and documents, as the earlier steps would."""
    clusters_art, _ = clustered.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan")
    )
    clusters_art.add_columns(
        {"top_words": words or [["apple"], ["car"], ["old"]]}, processor_name="ctfidf"
    )
    clusters_art.add_columns(
        {"top_docs": docs or [["red apple"], ["fast car"], ["old car"]]},
        processor_name="mmr",
    )


def _run(clustered, llm, **settings):
    step = ProcessorFactory.from_config({**STEP, **settings})
    step.set_llm(llm)
    collector = MetadataCollector()
    step.set_metadata_collector(collector)
    context = step.execute(clustered)
    _, clusters = context.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan"), return_data=True
    )
    return clusters, collector.get_for_processor("topics")


def test_step_writes_the_matched_topic_and_its_group_for_each_cluster(
    clustered, fake_llm
):
    _described(clustered)
    llm = fake_llm([{"label": "Fruit"}, {"label": "vehicles"}, {"label": "other"}])

    clusters, _ = _run(clustered, llm)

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
    assert llm.tools[0]["parameters"]["properties"]["label"]["enum"] == [
        "Fruit",
        "Other",
        "vehicles",
    ]


@pytest.mark.parametrize(
    "answer",
    [None, {"topic": "Fruit"}, {"label": 3}],
    ids=["failed", "no_label", "not_text"],
)
def test_cluster_without_a_label_gets_no_topic_and_counts_as_failed(
    clustered, fake_llm, answer
):
    _described(clustered)
    llm = fake_llm([{"label": "Fruit"}, {"label": "Fruit"}, answer])

    clusters, metadata = _run(clustered, llm, max_failed_share=0.5)

    assert (
        clusters["topics:topic"].tolist()[:2],
        clusters["topics:topic"].isna().tolist(),
        clusters["topics:category_type"].isna().tolist(),
    ) == (["Fruit", "Fruit"], [False, False, True], [False, False, True])
    assert (metadata["n_failed_requests"], metadata["n_unmatched_labels"]) == (1, 0)


def test_step_fails_and_writes_nothing_when_too_many_requests_gave_no_label(
    clustered, fake_llm
):
    _described(clustered)

    with pytest.raises(DataError, match="2 of 3 requests"):
        _run(clustered, fake_llm([None, None, {"label": "Fruit"}]))

    clusters_art, _ = clustered.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan")
    )
    assert "topics:topic" not in clusters_art.get_data()


def test_label_that_matches_no_category_leaves_topic_and_group_empty(
    clustered, fake_llm
):
    _described(clustered)

    clusters, metadata = _run(clustered, fake_llm([{"label": "Astronomy"}] * 3))

    assert (
        clusters["topics:topic"].isna().all(),
        clusters["topics:category_type"].isna().all(),
        metadata["n_failed_requests"],
        metadata["n_unmatched_labels"],
    ) == (True, True, 0, 3)


def test_running_again_replaces_the_topics_of_the_earlier_run(clustered, fake_llm):
    _described(clustered)
    _run(clustered, fake_llm([{"label": "Other"}] * 3))

    clusters, _ = _run(clustered, fake_llm([{"label": "Fruit"}] * 3))

    assert clusters["topics:topic"].tolist() == ["Fruit"] * 3


def test_cluster_without_keywords_is_not_sent_and_gets_no_topic(clustered, fake_llm):
    _described(clustered, words=[["apple"], ["car"], None])
    llm = fake_llm([{"label": "Fruit"}, {"label": "vehicles"}])

    clusters, metadata = _run(clustered, llm)

    assert (
        len(llm.prompts),
        clusters["topics:topic"].isna().tolist(),
        metadata["n_undescribed_clusters"],
    ) == (2, [False, False, True], 1)


def test_category_named_in_both_groups_is_refused():
    categories = {
        "topics": {"Advertising": "a"},
        "topics_for_cleaning_with_clustering": {"advertising": "b"},
    }

    with pytest.raises(ValidationError, match="defined twice"):
        ProcessorFactory.from_config({**STEP, "categories": categories})


def test_tool_without_a_label_argument_is_refused():
    tool = {"name": "t", "parameters": {"type": "object", "properties": {}}}

    with pytest.raises(ValidationError, match="label"):
        ProcessorFactory.from_config({**STEP, "tool_description": tool})


def test_keywords_naming_a_step_that_added_no_words_lists_the_columns_there_are(
    clustered, fake_llm
):
    _described(clustered)
    step = ProcessorFactory.from_config({**STEP, "keywords": "tfidf"})
    step.set_llm(fake_llm([]))

    with pytest.raises(ConfigError, match="tfidf:top_words; the clusters have ctfidf"):
        step.execute(clustered)
