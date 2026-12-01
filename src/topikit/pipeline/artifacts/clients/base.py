"""Artifact client base: saving, loading and slicing one file format."""

from abc import ABC, abstractmethod
from inspect import isabstract
from typing import Any, ClassVar

lazy from topikit.pipeline.artifacts.base import Artifact


class ArtifactClient[DataT](ABC):
    """I/O of one file format, such as parquet or npy."""

    _file_extension: ClassVar[str | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not isabstract(cls) and cls._file_extension is None:
            raise TypeError(f"{cls.__name__} must declare `_file_extension`")

    @classmethod
    @abstractmethod
    def save(cls, artifact: Artifact[Any], data: DataT) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, artifact: Artifact[Any]) -> DataT: ...

    @classmethod
    def slice(cls, data: DataT, indices: list[int] | None) -> DataT:
        """Return the rows at `indices`; None: all of `data`."""
        if indices is None:
            return data
        return cls._slice(data, indices)

    @classmethod
    @abstractmethod
    def _slice(cls, data: DataT, indices: list[int]) -> DataT: ...

    @classmethod
    def get_extension(cls) -> str:
        assert cls._file_extension is not None
        return cls._file_extension
