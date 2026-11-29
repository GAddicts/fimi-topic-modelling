"""Parquet client: DataFrames in .parquet files."""

from typing import Any, ClassVar

import pandas as pd

from nuikit.errors import DataError

from topikit.artifacts.clients.base import ArtifactClient
lazy from topikit.artifacts.base import Artifact


class ParquetClient(ArtifactClient[pd.DataFrame]):
    """I/O of DataFrames in Parquet format."""

    _file_extension: ClassVar[str | None] = ".parquet"

    @classmethod
    def save(cls, artifact: Artifact[Any], data: pd.DataFrame) -> None:
        # A caller can hand over anything: `data` comes from a step's output.
        if not isinstance(data, pd.DataFrame):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"expected pd.DataFrame, got {type(data).__name__}")
        artifact.path.parent.mkdir(parents=True, exist_ok=True)
        data.to_parquet(artifact.path, index=False)

    @classmethod
    def load(cls, artifact: Artifact[Any]) -> pd.DataFrame:
        if not artifact.path.exists():
            raise DataError(
                f"artifact {artifact.name} has no file at {artifact.path}; "
                "rerun the step that writes it, or fix its path under context.preload"
            )
        return pd.read_parquet(artifact.path)

    @classmethod
    def _slice(cls, data: pd.DataFrame, indices: list[int]) -> pd.DataFrame:
        return data.loc[list(indices)]
