"""Artifact base: the checkpointed record of one stored dataset, and its key."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from attrs import define, frozen

from nuikit.registry import Configurable, KindConfig

lazy from topikit.pipeline.artifacts.clients.base import ArtifactClient


@frozen
class ArtifactKey:
    """Identifier of one artifact: its kind and the name of the step that made it."""

    kind: str
    name: str


class ArtifactConfig(KindConfig):
    """What a checkpoint records of every artifact."""

    name: str
    path: Path


@define
class Artifact[C: ArtifactConfig](Configurable[C], ABC):
    """Dataset on disk, described by a config that checkpoints save and restore."""

    client: ClassVar[type[ArtifactClient[Any]]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not hasattr(cls, "client"):
            raise TypeError(
                f"{cls.__name__} must declare `client`, such as ParquetClient"
            )

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def path(self) -> Path:
        return self.config.path

    @property
    def key(self) -> ArtifactKey:
        return ArtifactKey(self.kind, self.name)

    @property
    def link_name(self) -> str:
        """Column of a parent table that links its rows to this artifact."""
        return f"{self.name}:{self.kind}"

    def resolve_fields(self, *, data: Any = None) -> None:
        """Fill the config fields that are read from the data.

        Args:
            data: the artifact's data when the caller holds it; None: read the file.
        """

    @abstractmethod
    def get_data(self, *, ids: Sequence[int] | np.ndarray | None = None) -> Any:
        """Load the data.

        Args:
            ids: link ids of a parent's rows, to return the data aligned with them;
                None: everything.
        """
