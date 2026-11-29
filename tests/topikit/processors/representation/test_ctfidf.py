"""c-TF-IDF representation ranks each cluster's words by their score in that cluster."""

import numpy as np
from scipy.sparse import csr_matrix

from topikit.artifacts import ArtifactKey
from topikit.processors.factory import ProcessorFactory
from topikit.processors.representation.ctfidf import extract_top_words


def test_top_words_are_the_highest_scored_of_each_row_and_skip_zero_scores():
    matrix = csr_matrix(np.array([[0.1, 0.9, 0.5], [0.0, 0.0, 0.3]]))
    words = np.array(["apple", "car", "road"])

    top = extract_top_words(matrix, words, top_n=2)

    assert top == [["car", "road"], ["road"]]


def test_step_adds_each_clusters_own_words_to_the_clusters_table(clustered):
    step = ProcessorFactory.from_config(
        {
            "kind": "ctfidf_representation",
            "name": "ctfidf",
            "top_n_words": 2,
            "ngram_range": [1, 1],
            "min_df": 0.0,
            "max_df": 1.0,
            "input_artifacts": {"clusters": "hdbscan", "messages": "etl_output"},
        }
    )

    context = step.execute(clustered)

    _, clusters = context.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan"), return_data=True
    )
    words = dict(zip(clusters["cluster_id"], clusters["ctfidf:top_words"], strict=True))
    assert (
        set(words[0]) < {"red", "green", "ripe", "apple"},
        set(words[1]) < {"fast", "slow", "car"},
        set(words[-1]),
    ) == (True, True, {"old", "car"})
