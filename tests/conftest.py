"""Fixtures and fakes shared by the tests: a small messages table and its context."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest
import rootutils
from attrs import define, field

from topikit.pipeline.artifacts import ArtifactFactory, ArtifactKey, ArtifactManager
from topikit.pipeline.context import ProcessingContext

# Sets PROJECT_ROOT, which configs/run.yaml reads, for tests that compose configs.
rootutils.setup_root(__file__, indicator=".project-root")

TEXTS = ["red apple", "green apple", "ripe apple", "fast car", "slow car", "old car"]
# Two tight groups in the plane, in the order of TEXTS.
POINTS = np.array(
    [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]]
)
MESSAGES = ArtifactKey("messages", "etl_output")
EMBEDDINGS = ArtifactKey("embeddings", "minilm")
CLUSTERS = ArtifactKey("clusters", "hdbscan")


@define
class FakeLLM:
    """LLM client that answers each prompt with the next scripted tool arguments."""

    answers: list[dict[str, Any] | None]
    prompts: list[str] = field(factory=list)
    system_prompts: list[str] = field(factory=list)
    tools: list[Mapping[str, Any]] = field(factory=list)
    checks: int = 0

    def check(self) -> None:
        self.checks += 1

    def call_tool(
        self, prompts: Sequence[str], *, system_prompt: str, tool: Mapping[str, Any]
    ) -> list[dict[str, Any] | None]:
        if len(prompts) != len(self.answers):
            raise AssertionError(
                f"{len(self.answers)} scripted answers for {len(prompts)} prompts"
            )
        self.prompts += prompts
        self.system_prompts.append(system_prompt)
        self.tools.append(tool)
        return list(self.answers)


@pytest.fixture
def fake_llm() -> type[FakeLLM]:
    """Return the FakeLLM class, to build a client with scripted answers."""
    return FakeLLM


@pytest.fixture
def context(tmp_path) -> ProcessingContext:
    """Return the context of a fresh run whose only artifact is the messages table."""
    path = tmp_path / "messages.parquet"
    pd.DataFrame({"text": TEXTS}).to_parquet(path, index=False)
    manager = ArtifactManager.restore(
        {"messages": [{"name": "etl_output", "path": path}]}
    )
    return ProcessingContext(
        working_dir=tmp_path / "run",
        step_id=-1,
        stage="initialized",
        artifact_manager=manager,
    )


@pytest.fixture
def embedded(context) -> ProcessingContext:
    """Return the context after an embedding step: a point of POINTS per message."""
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=context.working_dir / "minilm", name="minilm", data=POINTS
    )
    context.artifact_manager.register(
        artifact,
        parent_key=MESSAGES,
        link_metadata=[{"id": i} for i in range(len(POINTS))],
    )
    return context


@pytest.fixture
def clustered(embedded) -> ProcessingContext:
    """Return the context after clustering: apples in 0, cars in 1, the last noise."""
    labels = [0, 0, 0, 1, 1, -1]
    table = pd.DataFrame({"cluster_id": [0, 1, -1], "count": [3, 2, 1]})
    artifact = ArtifactFactory.build_and_save(
        "clusters", path=embedded.working_dir / "hdbscan", name="hdbscan", data=table
    )
    embedded.artifact_manager.register(
        artifact,
        parent_key=MESSAGES,
        link_metadata=[{"id": label, "proba": 1.0} for label in labels],
    )
    return embedded
