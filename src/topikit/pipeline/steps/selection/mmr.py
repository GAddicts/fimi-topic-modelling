"""`mmr_message_selection` step: picks representative, diverse messages per cluster."""

from collections.abc import Callable
from typing import Any, Self, cast

import numpy as np
from attrs import define
from pydantic import Field, PositiveInt, model_validator
lazy import pandas as pd
lazy from scipy.spatial.distance import cdist

from nuikit.config import Schema

from topikit.pipeline.artifacts import (
    ArtifactKey,
    ClustersArtifact,
    EmbeddingsArtifact,
    MessagesArtifact,
)
from topikit.pipeline.artifacts.types.dataframes import read_links
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.steps.base import AugmentationProcessor, ProcessorOutput
from topikit.pipeline.steps.base_config import (
    AugmentationProcessorConfig,
    artifact_input,
)
from topikit.pipeline.steps.factory import ProcessorFactory


class MMRMessageSelectionConfig(AugmentationProcessorConfig):
    """Settings of the `mmr_message_selection` step."""

    nr_docs: PositiveInt = Field(
        default=30, description="texts per cluster written to top_docs"
    )
    nr_candidates: PositiveInt = Field(
        default=50, description="messages nearest the centroid that are considered"
    )
    diversity: float = Field(
        default=0.5, ge=0, le=1, description="0: only relevance; 1: only diversity"
    )
    metric: str = Field(default="cosine", description="any scipy cdist metric")

    @model_validator(mode="after")
    def _enough_candidates(self) -> Self:
        if self.nr_candidates < self.nr_docs:
            raise ValueError(
                f"nr_candidates ({self.nr_candidates}) must be at least nr_docs "
                f"({self.nr_docs}): texts are selected among the candidates"
            )
        return self

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        clusters: str = artifact_input(ClustersArtifact, primary=True)
        messages: str = artifact_input(MessagesArtifact)
        embeddings: str = artifact_input(EmbeddingsArtifact)

    input_artifacts: InputArtifacts


@ProcessorFactory.register("mmr_message_selection")  # Outermost: attrs replaces it.
@define
class MMRMessageSelection(AugmentationProcessor[MMRMessageSelectionConfig]):
    """Step that adds a `top_docs` column to the clusters table."""

    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]:
        clusters_art = context.artifact_manager.get_table(input_keys["clusters"])
        messages_art, messages_df = context.artifact_manager.get_artifact(
            input_keys["messages"], return_data=True
        )
        _, embeddings = context.artifact_manager.get_artifact(
            input_keys["embeddings"],
            return_data=True,
            align_with=input_keys["messages"],
        )

        links = read_links(messages_df, clusters_art.link_name)
        df = links.rename(columns={"id": "cluster_id"})
        df["text"] = messages_df[messages_art.config.text_column].to_numpy()

        selected = select_representative_docs(
            df,
            embeddings,
            nr_docs=self.config.nr_docs,
            nr_candidates=self.config.nr_candidates,
            diversity=self.config.diversity,
            metric=self.config.metric,
        )

        clusters_art.add_columns(
            {"cluster_id": list(selected), "top_docs": list(selected.values())},
            merge_on="cluster_id",
            processor_name=self.name,
        )
        return None, context


# TODO: review against BERTopic's MMR, which also weighs keywords; it is ported
# as it was, and that code was generated without review.
def select_representative_docs(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    nr_docs: int = 4,
    nr_candidates: int = 20,
    diversity: float = 0.5,
    metric: str | Callable[..., float] = "cosine",
) -> dict[Any, list[str]]:
    """Select diverse representative texts for each cluster.

    Args:
        df: columns `text` and `cluster_id`, indexed from 0 in the row order of
            `embeddings`.
        embeddings: shape (n_docs, dim).
        nr_docs: texts to select per cluster.
        nr_candidates: texts nearest the cluster centroid to choose among.
        diversity: 0: only relevance to the centroid; 1: only diversity.
        metric: any scipy `cdist` metric, or a callable.

    Returns:
        The selected texts by cluster id, most relevant first.
    """
    results: dict[Any, list[str]] = {}

    for cluster_id in df["cluster_id"].dropna().unique():
        cluster_df = cast("pd.DataFrame", df[df["cluster_id"] == cluster_id]).copy()
        cluster_embs = embeddings[cluster_df.index.tolist()]

        centroid = cluster_embs.mean(axis=0, keepdims=True)
        cluster_df["relevance"] = _similarity(cluster_embs, centroid, metric).flatten()

        candidates = cluster_df.nlargest(nr_candidates, "relevance")
        cand_embs = embeddings[candidates.index]
        cand_relevance = candidates["relevance"].to_numpy()

        if len(candidates) <= nr_docs:
            results[cluster_id] = candidates["text"].tolist()
            continue

        selected = [0]
        remaining = set(range(1, len(candidates)))
        while len(selected) < nr_docs and remaining:
            remaining_idx = list(remaining)
            sim_to_selected = _similarity(
                cand_embs[remaining_idx], cand_embs[selected], metric
            ).max(axis=1)

            rel_norm = _normalize(cand_relevance[remaining_idx])
            sim_norm = _normalize(sim_to_selected)

            mmr = (1 - diversity) * rel_norm - diversity * sim_norm
            best = remaining_idx[int(np.argmax(mmr))]
            selected.append(best)
            remaining.remove(best)

        results[cluster_id] = candidates.iloc[selected]["text"].tolist()

    return results


def _similarity(
    x: np.ndarray, y: np.ndarray, metric: str | Callable[..., float]
) -> np.ndarray:
    """Turn distances into similarities: 1 / (1 + distance)."""
    return 1 / (1 + cdist(x, y, metric=metric))  # pyright: ignore[reportArgumentType, reportCallIssue]


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant array becomes ones."""
    ptp = np.ptp(arr)
    return (arr - arr.min()) / ptp if ptp > 1e-9 else np.ones_like(arr)
