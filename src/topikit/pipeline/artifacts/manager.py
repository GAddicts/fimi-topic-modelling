"""Artifact manager: registers artifacts, links children to parents, reads them back."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from attrs import define, field

from nuikit.errors import ConfigError
from nuikit.registry import KindConfig

from topikit.pipeline.artifacts.base import Artifact, ArtifactKey
from topikit.pipeline.artifacts.factory import ArtifactFactory
from topikit.pipeline.artifacts.types.dataframes import TableArtifact, read_links


@define
class ArtifactManager:
    """Artifacts of one run, a pool per kind in the order they were registered."""

    _registry: dict[str, list[Artifact[Any]]] = field(factory=dict, init=False)

    def register(
        self,
        artifact: Artifact[Any],
        *,
        parent_key: ArtifactKey | None = None,
        link_metadata: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Add `artifact` to its pool and link it to its parent table.

        `parent_key` names the table whose rows the artifact was computed from; None
        makes no link. With it, `link_metadata` is required: one mapping per parent
        row with at least an `id`, which locates the row's data in `artifact`.
        """
        parent = None
        if parent_key is not None:
            parent = self.get_table(parent_key)
            if link_metadata is None:
                raise ValueError("link_metadata is required when a parent is given")
            if any("id" not in link for link in link_metadata):
                raise ValueError(
                    "every link_metadata item needs an id: [{'id': 10, ...}, ...]"
                )

        # Linked first: an artifact whose links were refused must not stay registered.
        if parent is not None and link_metadata is not None:
            parent.add_columns(
                {artifact.kind: list(link_metadata)}, processor_name=artifact.name
            )
        self._registry.setdefault(artifact.kind, []).append(artifact)

    def get_artifact(
        self,
        key: ArtifactKey,
        *,
        return_data: bool = False,
        align_with: ArtifactKey | None = None,
    ) -> tuple[Artifact[Any], Any]:
        """Return the newest artifact registered under `key`, and its data if asked.

        Without `return_data` the second item is None. `align_with` names a parent
        table to follow: the data is then what the parent's rows link to, in the
        parent's row order.
        """
        ArtifactFactory.get_class(key.kind)
        pool = self._registry.get(key.kind, [])
        found = next((a for a in reversed(pool) if a.name == key.name), None)
        if found is None:
            names = ", ".join(a.name for a in pool) or "none"
            raise ConfigError(
                f"no {key.kind} artifact named {key.name}; registered: {names}; "
                "name a step that runs earlier, or an artifact of context.preload"
            )
        if not return_data:
            return found, None
        if align_with is None:
            return found, found.get_data()

        parent_df = self.get_table(align_with).get_data()
        if found.link_name not in parent_df:
            raise ConfigError(
                f"cannot align: {key.kind} artifact {key.name} is not linked "
                f"to {align_with.kind} artifact {align_with.name}; "
                "pass the table it was computed from"
            )
        ids = read_links(parent_df, found.link_name)["id"].to_numpy(dtype=float)
        n_missing = int(np.isnan(ids).sum())
        if n_missing:
            raise ConfigError(
                f"cannot align: {n_missing} of {len(ids)} rows of "
                f"{align_with.kind} artifact {align_with.name} have no link to "
                f"{key.kind} artifact {key.name}; pass the table it was computed from"
            )
        return found, found.get_data(ids=ids.astype(int))

    def keys(self) -> set[ArtifactKey]:
        """Return the key of every registered artifact."""
        return {artifact.key for pool in self._registry.values() for artifact in pool}

    def get_table(self, key: ArtifactKey) -> TableArtifact[Any]:
        """Return the newest table registered under `key`, to link or add columns to."""
        artifact, _ = self.get_artifact(key)
        if not isinstance(artifact, TableArtifact):
            raise TypeError(f"artifact {key} must be a table")
        return artifact

    def serialize(self) -> dict[str, list[dict[str, Any]]]:
        """Return every artifact's config as JSON data, by kind."""
        return {
            kind: [artifact.config.model_dump(mode="json") for artifact in pool]
            for kind, pool in self._registry.items()
        }

    @classmethod
    def restore(
        cls, data: Mapping[str, Sequence[Mapping[str, Any] | KindConfig]]
    ) -> ArtifactManager:
        """Rebuild a manager from artifact configs by kind; the files must exist."""
        manager = cls()
        for kind, entries in data.items():
            for entry in entries:
                if isinstance(entry, KindConfig):
                    config, listed = entry, entry.kind
                else:
                    config, listed = {**entry, "kind": kind}, entry.get("kind", kind)
                if listed != kind:
                    raise ConfigError(
                        f"an artifact of kind {listed} is listed under {kind}; "
                        "list it under its own kind"
                    )
                artifact = ArtifactFactory.from_config(config)
                artifact.resolve_fields()
                manager._registry.setdefault(kind, []).append(artifact)
        return manager
