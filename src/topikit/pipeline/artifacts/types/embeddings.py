"""Embeddings artifact: one vector per row of the table it links to."""

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
from attrs import define

from nuikit.errors import DataError

from topikit.pipeline.artifacts.base import Artifact, ArtifactConfig
from topikit.pipeline.artifacts.clients import NumpyClient
from topikit.pipeline.artifacts.clients.base import ArtifactClient
from topikit.pipeline.artifacts.factory import ArtifactFactory


class EmbeddingsArtifactConfig(ArtifactConfig):
    """Record of an array of embeddings."""

    indices: list[int] | None = None


@ArtifactFactory.register("embeddings")  # Outermost: attrs replaces the class below it.
@define
class EmbeddingsArtifact(Artifact[EmbeddingsArtifactConfig]):
    """Array of embeddings in an .npy file."""

    client: ClassVar[type[ArtifactClient[Any]]] = NumpyClient

    def get_data(self, *, ids: Sequence[int] | np.ndarray | None = None) -> np.ndarray:
        data = self.client.slice(self.client.load(self), self.config.indices)
        if ids is None:
            return data
        ids = np.asarray(ids)
        outside = ids[(ids < 0) | (ids >= len(data))]
        if len(outside):
            raise DataError(
                f"embeddings artifact {self.name} has {len(data)} rows, and a link "
                f"names row {int(outside[0])}; rerun the step that wrote it"
            )
        return data[ids]
