"""Table artifacts resolve their columns and rows, and add columns to their rows."""

from typing import Any

import pandas as pd
import pytest

from nuikit.errors import DataError

from topikit.artifacts import ArtifactFactory, ArtifactKey
from topikit.artifacts.types.dataframes import read_links


def _table(tmp_path, frame, *, kind="clusters", **fields) -> Any:
    path = tmp_path / "table.parquet"
    frame.to_parquet(path, index=False)
    artifact = ArtifactFactory.build(kind, path=path, name="t", **fields)
    artifact.resolve_fields()
    return artifact


def test_resolving_reads_columns_and_rows_from_the_file(tmp_path):
    artifact = _table(tmp_path, pd.DataFrame({"cluster_id": [0, 1], "count": [3, 2]}))

    assert (artifact.config.columns, artifact.config.indices) == (
        ["cluster_id", "count"],
        [0, 1],
    )


def test_resolving_keeps_columns_and_rows_that_are_already_set(tmp_path):
    frame = pd.DataFrame({"cluster_id": [0, 1, 2], "count": [3, 2, 1]})

    artifact = _table(tmp_path, frame, columns=["count"], indices=[2])

    assert artifact.get_data().to_dict("list") == {"count": [1]}


def test_messages_without_their_text_column_are_a_data_error(tmp_path):
    with pytest.raises(DataError, match="text_column"):
        _table(tmp_path, pd.DataFrame({"body": ["a"]}), kind="messages")


def test_added_column_is_written_for_the_artifacts_rows_and_prefixed(tmp_path):
    artifact = _table(tmp_path, pd.DataFrame({"cluster_id": [0, 1, 2]}), indices=[0, 2])

    artifact.add_columns({"links": [{"id": 5}, {"id": 7}]}, processor_name="step")

    written = pd.read_parquet(artifact.path)["step:links"].tolist()
    assert (written, artifact.config.columns) == (
        [{"id": 5}, None, {"id": 7}],
        ["cluster_id", "step:links"],
    )


def test_added_column_with_the_wrong_number_of_values_is_refused(tmp_path):
    artifact = _table(tmp_path, pd.DataFrame({"cluster_id": [0, 1]}))

    with pytest.raises(ValueError, match="1 values for 2 rows"):
        artifact.add_columns({"x": [1]})


def test_merged_columns_follow_the_key_and_leave_unmatched_rows_empty(tmp_path):
    artifact = _table(tmp_path, pd.DataFrame({"cluster_id": [-1, 0, 1]}))

    artifact.add_columns(
        {"cluster_id": [1, 0], "top_words": [["car"], ["apple"]]},
        merge_on="cluster_id",
        processor_name="ctfidf",
    )

    words = artifact.get_data()["ctfidf:top_words"]
    assert (words[0] is None, list(words[1]), list(words[2])) == (
        True,
        ["apple"],
        ["car"],
    )


def test_merge_key_that_is_not_among_the_columns_is_refused(tmp_path):
    artifact = _table(tmp_path, pd.DataFrame({"cluster_id": [0]}))

    with pytest.raises(ValueError, match="merge_on"):
        artifact.add_columns({"x": [1]}, merge_on="cluster_id")


def test_clusters_data_can_be_cut_to_the_ids_a_parent_links_to(tmp_path):
    artifact = _table(tmp_path, pd.DataFrame({"cluster_id": [-1, 0, 1]}))

    assert artifact.get_data(ids=[0, 0, 1])["cluster_id"].tolist() == [0, 1]


def test_messages_cannot_be_aligned_with_a_parent(context):
    table = context.artifact_manager.get_table(ArtifactKey("messages", "etl_output"))

    with pytest.raises(TypeError, match="cannot be aligned"):
        table.get_data(ids=[0])


def test_links_read_as_one_row_per_table_row_with_gaps_for_unlinked_rows():
    table = pd.DataFrame(
        {"hdbscan:clusters": [{"id": 3, "proba": 0.5}, None, {"id": 1, "proba": 1.0}]},
        index=[10, 20, 30],
    )

    links = read_links(table, "hdbscan:clusters")

    assert (
        links["id"].tolist()[0],
        links["id"].isna().tolist(),
        list(links.index),
    ) == (
        3,
        [False, True, False],
        [0, 1, 2],
    )
