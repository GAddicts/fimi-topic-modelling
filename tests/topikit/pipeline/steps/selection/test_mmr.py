"""MMR selection starts at the centroid, then trades relevance for diversity."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.steps.factory import ProcessorFactory
from topikit.pipeline.steps.selection.mmr import select_representative_docs

# One cluster on a line: `c` sits on the centroid, `b` and `d` beside it.
LINE = np.array([[0.0], [0.9], [1.0], [1.1], [2.0]])
DOCS = pd.DataFrame({"text": list("abcde"), "cluster_id": [7] * 5})


def test_cluster_smaller_than_the_quota_gives_all_texts_most_relevant_first():
    selected = select_representative_docs(DOCS, LINE, nr_docs=10, metric="euclidean")

    assert (selected[7][0], sorted(selected[7])) == ("c", list("abcde"))


def test_without_diversity_the_texts_nearest_the_centroid_win():
    selected = select_representative_docs(
        DOCS, LINE, nr_docs=3, diversity=0.0, metric="euclidean"
    )

    assert sorted(selected[7]) == ["b", "c", "d"]


def test_full_diversity_prefers_the_text_farthest_from_what_is_selected():
    selected = select_representative_docs(
        DOCS, LINE, nr_docs=2, diversity=1.0, metric="euclidean"
    )

    assert (selected[7][0], selected[7][1] in {"a", "e"}) == ("c", True)


def test_only_the_candidates_nearest_the_centroid_are_considered():
    selected = select_representative_docs(
        DOCS, LINE, nr_docs=2, nr_candidates=3, diversity=1.0, metric="euclidean"
    )

    assert set(selected[7]) <= {"b", "c", "d"}


def test_step_adds_the_selected_texts_of_each_cluster_to_the_clusters_table(clustered):
    step = ProcessorFactory.from_config(
        {
            "kind": "mmr_message_selection",
            "name": "mmr",
            "nr_docs": 2,
            "metric": "euclidean",
            "input_artifacts": {
                "clusters": "hdbscan",
                "messages": "etl_output",
                "embeddings": "minilm",
            },
        }
    )

    context = step.execute(clustered)

    _, clusters = context.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan"), return_data=True
    )
    docs = {
        row.cluster_id: sorted(row[2])
        for row in clusters[["cluster_id", "mmr:top_docs"]].itertuples()
    }
    assert (
        len(docs[0]),
        set(docs[0]) <= {"red apple", "green apple", "ripe apple"},
    ) == (
        2,
        True,
    )
    assert (docs[1], docs[-1]) == (["fast car", "slow car"], ["old car"])


def test_fewer_candidates_than_texts_to_select_is_refused():
    step = {
        "kind": "mmr_message_selection",
        "name": "mmr",
        "nr_docs": 5,
        "nr_candidates": 3,
        "input_artifacts": {
            "clusters": "hdbscan",
            "messages": "etl_output",
            "embeddings": "minilm",
        },
    }

    with pytest.raises(ValidationError, match="at least nr_docs"):
        ProcessorFactory.from_config(step)


def test_running_again_with_another_quota_replaces_the_selected_texts(clustered):
    def top_docs(nr_docs):
        step = ProcessorFactory.from_config(
            {
                "kind": "mmr_message_selection",
                "name": "mmr",
                "nr_docs": nr_docs,
                "input_artifacts": {
                    "clusters": "hdbscan",
                    "messages": "etl_output",
                    "embeddings": "minilm",
                },
            }
        )
        context = step.execute(clustered)
        _, clusters = context.artifact_manager.get_artifact(
            ArtifactKey("clusters", "hdbscan"), return_data=True
        )
        return [len(docs) for docs in clusters["mmr:top_docs"]]

    assert (top_docs(1), top_docs(3)) == ([1, 1, 1], [3, 2, 1])
