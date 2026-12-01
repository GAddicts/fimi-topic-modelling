"""Table artifacts: messages and clusters, with the columns that link children."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, cast

import numpy as np
from attrs import define
from pydantic import field_validator
lazy import pandas as pd

from nuikit.errors import DataError

from topikit.pipeline.artifacts.base import Artifact, ArtifactConfig
from topikit.pipeline.artifacts.clients import ParquetClient
from topikit.pipeline.artifacts.clients.base import ArtifactClient
from topikit.pipeline.artifacts.factory import ArtifactFactory


def read_links(table: pd.DataFrame, link_name: str) -> pd.DataFrame:
    """Return a link column of `table` as a frame: a row per table row, from 0.

    A row without a link becomes a row of missing values. The frame always has the
    column `id`, also for a table without rows or links.
    """
    records = [
        link if isinstance(link, Mapping) else {} for link in table[link_name].tolist()
    ]
    links = pd.DataFrame.from_records(records, index=range(len(records)))
    if "id" not in links:
        links["id"] = np.nan
    return links


class TableArtifactConfig(ArtifactConfig):
    """Record of a table: which columns and rows of the file belong to it."""

    columns: list[str] | None = None
    indices: list[int] | None = None

    @field_validator("indices", mode="before")
    @classmethod
    def _row_numbers(cls, value: Any) -> Any:
        """Take an array or an index of row numbers, in any order, as a sorted list.

        Tables are read in row order, so the order given carries no meaning.
        """
        if value is None:
            return None
        numbers = value.tolist() if hasattr(value, "tolist") else list(value)
        if len(set(numbers)) != len(numbers):
            raise ValueError("indices name a row twice; list each row number once")
        return sorted(numbers)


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
        return self.client.slice(raw, self.config.indices)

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
        """Write columns to the file, for this artifact's rows only.

        Without `merge_on`, each of `columns` has one value per row, in row order.
        With it, `merge_on` is one of `columns` and the others are joined on it.
        `processor_name` is the step that adds the columns, which are then named
        `<processor_name>:<column>`. A column the file already has is overwritten
        for these rows and kept for the others.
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
        if not pd.Index(indices).isin(df.index).all():
            raise DataError(
                f"artifact {self.key} names rows that {self.path} does not have: "
                "the file changed since the artifact was registered; restore it, "
                "or rerun the step that wrote it"
            )
        if merge_on is None:
            for name, values in named.items():
                if len(values) != len(indices):
                    raise ValueError(
                        f"column {name} has {len(values)} values "
                        f"for {len(indices)} rows"
                    )
            rows = {name: list(values) for name, values in named.items()}
        else:
            merge_df = pd.DataFrame({merge_on: columns[merge_on], **named})
            merged = df.loc[indices, [merge_on]].merge(
                merge_df, on=merge_on, how="left"
            )
            rows = {name: merged[name].tolist() for name in named}

        for name, values in rows.items():
            column = (
                df[name].astype(object)
                if name in df.columns
                else pd.Series(None, index=df.index, dtype=object)
            )
            column.loc[indices] = pd.Series(values, index=indices, dtype=object)
            df[name] = column

        self.client.save(self, df)
        # Only its own columns: a table shares its file with its subsets, and their
        # links cover only their rows.
        known = self.config.columns or []
        added = [name for name in rows if name not in known]
        self.config = self.config.model_copy(update={"columns": [*known, *added]})


class MessagesArtifactConfig(TableArtifactConfig):
    """Record of a table of messages."""

    text_column: str = "text"


@ArtifactFactory.register("messages")  # Outermost: attrs replaces the class below it.
@define
class MessagesArtifact(TableArtifact[MessagesArtifactConfig]):
    """Table of messages, one text per row."""

    def resolve_fields(self, *, data: Any = None) -> None:
        super().resolve_fields(data=data)
        if self.config.indices == []:
            raise DataError(
                f"messages artifact {self.name} at {self.path} has no rows; "
                "fix its path under context.preload"
            )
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
