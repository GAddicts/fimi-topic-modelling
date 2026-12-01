"""c-TF-IDF representation ranks each cluster's words by their score in that cluster."""

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.steps.factory import ProcessorFactory
from topikit.pipeline.steps.representation.ctfidf import extract_top_words

STEP = {
    "kind": "ctfidf_representation",
    "name": "ctfidf",
    "top_n_words": 2,
    "ngram_range": [1, 1],
    "min_df": 0.0,
    "max_df": 1.0,
    "input_artifacts": {"clusters": "hdbscan", "messages": "etl_output"},
}


def test_top_words_are_the_highest_scored_of_each_row_and_skip_zero_scores():
    matrix = csr_matrix(np.array([[0.1, 0.9, 0.5], [0.0, 0.0, 0.3]]))
    words = np.array(["apple", "car", "road"])

    top = extract_top_words(matrix, words, top_n=2)

    assert top == [["car", "road"], ["road"]]


def test_words_with_a_negative_score_are_left_out():
    matrix = csr_matrix(np.array([[0.5, -2.0, 0.0]]))

    top = extract_top_words(matrix, np.array(["good", "bad", "none"]), top_n=3)

    assert top == [["good"]]


def _top_words(context, **settings) -> dict:
    step = ProcessorFactory.from_config({**STEP, **settings})
    context = step.execute(context)
    _, clusters = context.artifact_manager.get_artifact(
        ArtifactKey("clusters", "hdbscan"), return_data=True
    )
    return {
        cluster: list(words)
        for cluster, words in zip(
            clusters["cluster_id"], clusters["ctfidf:top_words"], strict=True
        )
    }


def test_seed_word_too_frequent_for_a_positive_idf_is_not_pushed_down():
    # `often` is counted 20 times against 11 words per cluster, so its BM25 IDF is
    # negative: a multiplier would only lower it.
    counts = csr_matrix(np.array([[10, 1, 0], [10, 0, 1]]))
    words = np.array(["often", "left", "right"])
    plain: Any = ProcessorFactory.from_config(STEP)
    seeded: Any = ProcessorFactory.from_config({**STEP, "seed_words": ["often"]})

    scores = seeded._fit_transform(counts, words).toarray()

    assert (scores[0, 0] < 0, scores.tolist()) == (
        True,
        plain._fit_transform(counts, words).toarray().tolist(),
    )


def test_seed_word_is_ranked_first_in_its_cluster(clustered):
    words = _top_words(clustered, bm25_weighting=False, seed_words=["green"])

    assert words[0][0] == "green"


def test_clusters_get_no_words_when_the_default_limits_prune_them_all(clustered):
    words = _top_words(clustered, min_df=0.1, max_df=0.3)

    assert words == {0: [], 1: [], -1: []}


def test_step_adds_each_clusters_own_words_to_the_clusters_table(clustered):
    step = ProcessorFactory.from_config(STEP)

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
