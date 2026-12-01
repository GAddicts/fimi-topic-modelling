"""NumPy client: arrays in .npy files."""

from typing import Any, ClassVar

import numpy as np

from nuikit.errors import DataError

from topikit.pipeline.artifacts.clients.base import ArtifactClient
lazy from topikit.pipeline.artifacts.base import Artifact


class NumpyClient(ArtifactClient[np.ndarray]):
    """I/O of NumPy arrays in .npy format."""

    _file_extension: ClassVar[str | None] = ".npy"

    @classmethod
    def save(cls, artifact: Artifact[Any], data: np.ndarray) -> None:
        # A caller can hand over anything: `data` comes from a step's output.
        if not isinstance(data, np.ndarray):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"expected np.ndarray, got {type(data).__name__}")
        artifact.path.parent.mkdir(parents=True, exist_ok=True)
        part = artifact.path.with_name(artifact.path.name + ".part")
        # An open file: given a path, `np.save` would append .npy to it.
        with part.open("wb") as file:
            np.save(file, data)
        part.replace(artifact.path)

    @classmethod
    def load(cls, artifact: Artifact[Any]) -> np.ndarray:
        if not artifact.path.exists():
            raise DataError(
                f"artifact {artifact.name} has no file at {artifact.path}; "
                "rerun the step that writes it"
            )
        return np.load(artifact.path)

    @classmethod
    def _slice(cls, data: np.ndarray, indices: list[int]) -> np.ndarray:
        return data[indices]
