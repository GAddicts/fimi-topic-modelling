"""Artifact factory: the registry of artifact kinds and how one is built."""

from pathlib import Path
from typing import Any

from nuikit.registry import ConfigurableFactory

from topikit.pipeline.artifacts.base import Artifact


class ArtifactFactory(ConfigurableFactory[Artifact[Any]]):
    """Registry of artifact kinds; a checkpoint entry's `kind` selects one."""

    @classmethod
    def build(cls, kind: str, *, path: Path, name: str, **fields: Any) -> Artifact[Any]:
        """Build the record of an artifact, giving `path` its client's extension.

        `path` is the artifact's file, or a directory, where the file is named after
        `kind`. `name` is the step that makes the artifact, and `fields` are the
        other fields of the kind's config.
        """
        extension = cls.get_class(kind).client.get_extension()
        if not path.suffix:
            path = path / kind
        path = path.with_suffix(extension)
        return cls.from_config({"kind": kind, "name": name, "path": path, **fields})

    @classmethod
    def clone(cls, source: Artifact[Any], **overrides: Any) -> Artifact[Any]:
        """Return a copy of `source` with config fields overridden, on the same file."""
        # Validated again: `model_copy(update=...)` would take any value as it is.
        config = source.config
        return cls.from_config(
            type(config).model_validate({**config.model_dump(), **overrides})
        )

    @classmethod
    def build_and_save(
        cls, kind: str, *, path: Path, name: str, data: Any, **fields: Any
    ) -> Artifact[Any]:
        artifact = cls.build(kind, path=path, name=name, **fields)
        artifact.resolve_fields(data=data)
        artifact.client.save(artifact, data)
        return artifact

    @classmethod
    def build_and_load(
        cls, kind: str, *, path: Path, name: str, **fields: Any
    ) -> tuple[Artifact[Any], Any]:
        artifact = cls.build(kind, path=path, name=name, **fields)
        data = artifact.client.load(artifact)
        artifact.resolve_fields(data=data)
        return artifact, data
