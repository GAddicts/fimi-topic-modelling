"""The two-stage recipe runs end to end with the real models and a scripted LLM."""

import json
import random
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import pytest
from attrs import define
from hydra import compose, initialize_config_dir

from topikit import paths
from topikit.cli import run

pytestmark = pytest.mark.integration

WORDS = {
    "football": ["goal", "match", "striker", "league", "referee", "penalty", "coach"],
    "cooking": ["recipe", "oven", "garlic", "pasta", "simmer", "flour", "butter"],
    "space": ["rocket", "orbit", "satellite", "astronaut", "launch", "galaxy", "lunar"],
}


@define
class _DropsCooking:
    """LLM client that calls a cluster a wanted topic, and a cooking one advertising."""

    def check(self) -> None:
        pass

    def call_tool(
        self, prompts: Sequence[str], *, system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        return [
            {"label": "advertising" if "cooking" in p else "Economy and Prices"}
            for p in prompts
        ]


def test_two_stage_recipe_drops_the_unwanted_topic_and_clusters_the_rest_again(
    tmp_path, monkeypatch
):
    rng = random.Random(0)
    texts = [
        f"The {topic} story: {' '.join(rng.sample(words, 5))}."
        for topic, words in WORDS.items()
        for _ in range(40)
    ]
    messages = tmp_path / "messages.parquet"
    pd.DataFrame({"text": texts}).to_parquet(messages, index=False)
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(run.openai, "from_config", lambda config: _DropsCooking())
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(
            config_name="run",
            overrides=[
                "run_name=t",
                "pipeline/recipe=two_stage",
                f"context.preload.messages=[{{name: etl_output, path: {messages}}}]",
                "pipeline.steps.cwc_umap.n_components=5",
                "pipeline.steps.umap.n_components=5",
                "pipeline.steps.sbert.show_progress=false",
            ],
        )

    run.main(cfg)

    run_dir = tmp_path / "runs" / "t"
    metadata = json.loads((run_dir / "metadata" / "ml.json").read_text())
    table = pd.read_parquet(messages)
    kept: Any = table[table["hdbscan:clusters"].notna()]
    assert metadata["cwc_topic_classification"]["n_failed_requests"] == 0
    assert 0 < len(kept) == metadata["cwc_filter"]["out_messages"] < len(texts)
    assert not kept["text"].str.contains("cooking").any()
    assert metadata["hdbscan"]["n_clusters"] >= 2
