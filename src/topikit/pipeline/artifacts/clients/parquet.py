"""Parquet client: DataFrames in .parquet files."""

from typing import Any, ClassVar

import pandas as pd

from nuikit.errors import DataError

from topikit.pipeline.artifacts.clients.base import ArtifactClient
lazy from topikit.pipeline.artifacts.base import Artifact


class ParquetClient(ArtifactClient[pd.DataFrame]):
    """I/O of DataFrames in Parquet format."""

    _file_extension: ClassVar[str | None] = ".parquet"

    @classmethod
    def save(cls, artifact: Artifact[Any], data: pd.DataFrame) -> None:
        # A caller can hand over anything: `data` comes from a step's output.
        if not isinstance(data, pd.DataFrame):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"expected pd.DataFrame, got {type(data).__name__}")
        artifact.path.parent.mkdir(parents=True, exist_ok=True)
        # Tables are rewritten in place: an interrupted write must not truncate one.
        part = artifact.path.with_name(artifact.path.name + ".part")
        data.to_parquet(part, index=False)
        part.replace(artifact.path)

    @classmethod
    def load(cls, artifact: Artifact[Any]) -> pd.DataFrame:
        if not artifact.path.exists():
            raise DataError(
                f"artifact {artifact.name} has no file at {artifact.path}; "
                "rerun the step that writes it, or fix its path under context.preload"
            )
        return _positional(pd.read_parquet(artifact.path))

    @classmethod
    def _slice(cls, data: pd.DataFrame, indices: list[int]) -> pd.DataFrame:
        return data.loc[list(indices)]


def _positional(data: pd.DataFrame) -> pd.DataFrame:
    """Return `data` indexed by row position, which is how artifacts identify rows.

    `save` writes no index, so an index that a file was given elsewhere would name
    other rows after the first rewrite. A named one is kept as a column.
    """
    if isinstance(data.index, pd.RangeIndex) and data.index.equals(
        pd.RangeIndex(len(data))
    ):
        return data
    keep = data.index.name is not None and data.index.name not in data.columns
    return data.reset_index(drop=not keep)
