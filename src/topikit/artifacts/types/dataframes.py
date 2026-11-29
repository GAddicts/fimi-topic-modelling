"""Table artifacts: messages and clusters, with the columns that link children."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, cast

import numpy as np
from attrs import define
lazy import pandas as pd

from nuikit.errors import DataError

from topikit.artifacts.base import Artifact, ArtifactConfig
from topikit.artifacts.clients import ParquetClient
from topikit.artifacts.clients.base import ArtifactClient
from topikit.artifacts.factory import ArtifactFactory


def read_links(table: pd.DataFrame, link_name: str) -> pd.DataFrame:
    """Return a link column of `table` as a frame: a row per table row, from 0.

    A row without a link becomes a row of missing values.
    """
    records = [
        link if isinstance(link, Mapping) else {} for link in table[link_name].tolist()
    ]
    return pd.DataFrame.from_records(records, index=range(len(records)))


class TableArtifactConfig(ArtifactConfig):
    """Record of a table: which columns and rows of the file belong to it."""

    columns: list[str] | None = None
    indices: list[int] | None = None


@define
class TableArtifact[C: TableArtifactConfig](Artifact[C]):
    """Table in a parquet file that children link to through columns.

    A child adds the column `<child name>:<child kind>` holding one mapping per row:
    `{"id": row_number}` for embeddings, `{"id": cluster_id, "proba": ...}` for
    clusters.
    """

    # TODO: move the pandas logic here and leave the client only I/O; it stays
    # split as in the pipeline this was ported from until a second table format.
    client: ClassVar[type[ArtifactClient[Any]]] = ParquetClient

    def get_data(
        self, *, ids: Sequence[int] | np.ndarray | None = None
    ) -> pd.DataFrame:
        if ids is not None:
            raise TypeError(f"artifact {self.key} cannot be aligned with a parent")
        raw = self.client.load(self)
        if self.config.columns is not None:
            raw = raw[self.config.columns]
        return self.client.slice(raw, self.config.indices).sort_index()

    def resolve_fields(self, *, data: Any = None) -> None:
        columns, indices = self.config.columns, self.config.indices
        if columns is not None and indices is not None:
            return
        df = self.client.load(self) if data is None else data
        if columns is None:
            columns = df.columns.tolist()
        if indices is None:
            indices = df.index.tolist()
        self.config = self.config.model_copy(
            update={"columns": columns, "indices": indices}
        )

    def add_columns(
        self,
        columns: Mapping[str, Sequence[Any]],
        *,
        merge_on: str | None = None,
        processor_name: str | None = None,
    ) -> None:
        """Write new columns to the file, for this artifact's rows only.

        Without `merge_on`, each of `columns` has one value per row, in row order.
        With it, `merge_on` is one of `columns` and the others are joined on it.
        `processor_name` is the step that adds the columns, which are then named
        `<processor_name>:<column>`.
        """
        if merge_on is not None and merge_on not in columns:
            raise ValueError(
                f"`merge_on` must be one of the columns {list(columns)}, got {merge_on}"
            )
        indices = self.config.indices
        if indices is None:
            raise RuntimeError(f"artifact {self.key} is not resolved")
        prefix = f"{processor_name}:" if processor_name else ""
        named = {
            f"{prefix}{name}": values
            for name, values in columns.items()
            if name != merge_on
        }

        df = self.client.load(self)
        if merge_on is None:
            for name, values in named.items():
                if len(values) != len(indices):
                    raise ValueError(
                        f"column {name} has {len(values)} values "
                        f"for {len(indices)} rows"
                    )
                df[name] = pd.Series(list(values), index=indices, dtype=object)
        else:
            merge_df = pd.DataFrame({merge_on: columns[merge_on], **named})
            new = [name for name in named if name not in df.columns]
            merged = df.loc[indices, [merge_on]].merge(
                merge_df, on=merge_on, how="left"
            )
            merged.index = indices
            for name in new:
                df[name] = merged[name]

        self.client.save(self, df)
        self.config = self.config.model_copy(update={"columns": df.columns.tolist()})


class MessagesArtifactConfig(TableArtifactConfig):
    """Record of a table of messages."""

    text_column: str = "text"


@ArtifactFactory.register("messages")  # Outermost: attrs replaces the class below it.
@define
class MessagesArtifact(TableArtifact[MessagesArtifactConfig]):
    """Table of messages, one text per row."""

    def resolve_fields(self, *, data: Any = None) -> None:
        super().resolve_fields(data=data)
        columns = self.config.columns or []
        if self.config.text_column not in columns:
            raise DataError(
                f"messages artifact {self.name} has no column "
                f"{self.config.text_column}; its columns are {columns}; "
                "set its text_column"
            )


class ClustersArtifactConfig(TableArtifactConfig):
    """Record of a table of clusters."""


@ArtifactFactory.register("clusters")  # Outermost: attrs replaces the class below it.
@define
class ClustersArtifact(TableArtifact[ClustersArtifactConfig]):
    """Table of clusters, one `cluster_id` per row."""

    def get_data(
        self, *, ids: Sequence[int] | np.ndarray | None = None
    ) -> pd.DataFrame:
        data = super().get_data()
        if ids is None:
            return data
        return cast("pd.DataFrame", data[data["cluster_id"].isin(list(ids))]).copy()
