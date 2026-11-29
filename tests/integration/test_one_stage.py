"""The one-stage recipe runs end to end with the real models on a few messages."""

import json
import random

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from topikit import paths
from topikit.cli import run

pytestmark = pytest.mark.integration

WORDS = {
    "football": ["goal", "match", "striker", "league", "referee", "penalty", "coach"],
    "cooking": ["recipe", "oven", "garlic", "pasta", "simmer", "flour", "butter"],
    "space": ["rocket", "orbit", "satellite", "astronaut", "launch", "galaxy", "lunar"],
}


def test_one_stage_recipe_clusters_messages_and_keeps_the_ones_that_are_not_noise(
    tmp_path, monkeypatch
):
    rng = random.Random(0)
    texts = [
        f"The {topic} story: {' '.join(rng.sample(words, 5))}."
        for topic, words in WORDS.items()
        for _ in range(30)
    ]
    messages = tmp_path / "messages.parquet"
    pd.DataFrame({"text": texts}).to_parquet(messages, index=False)
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="run",
            overrides=[
                "run_name=t",
                f"context.preload.messages=[{{name: etl_output, path: {messages}}}]",
                # The recipe's 100 dimensions need more messages than these.
                "pipeline.steps.umap.n_components=5",
                "pipeline.steps.sbert.show_progress=false",
            ],
        )

    run.main(cfg)

    run_dir = tmp_path / "runs" / "t"
    clusters = pd.read_parquet(run_dir / "hdbscan" / "clusters.parquet")
    metadata = json.loads((run_dir / "metadata" / "ml.json").read_text())
    assert metadata["minilm"]["num_embeddings"] == 90
    assert metadata["hdbscan"]["n_clusters"] >= 2
    assert sum(clusters["count"].tolist()) == 90
    assert "mmr:top_docs" in clusters.columns
    assert (
        metadata["noise_filter"]["out_messages"] == 90 - metadata["hdbscan"]["n_noise"]
    )
