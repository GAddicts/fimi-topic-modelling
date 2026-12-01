"""The Parquet client round-trips frames and reports a missing file as a data error."""

import pandas as pd
import pytest

from nuikit.errors import DataError

from topikit.pipeline.artifacts import ArtifactFactory
from topikit.pipeline.artifacts.clients import ParquetClient


def test_saved_frame_loads_back_and_slices_by_index_label(tmp_path):
    artifact = ArtifactFactory.build(
        "clusters", path=tmp_path / "step", name="c", columns=["x"], indices=[0, 1, 2]
    )
    data = pd.DataFrame({"x": [10, 20, 30]})

    ParquetClient.save(artifact, data)
    loaded = ParquetClient.load(artifact)

    assert (
        loaded["x"].tolist(),
        ParquetClient.slice(loaded, [2, 0])["x"].tolist(),
    ) == (
        [10, 20, 30],
        [30, 10],
    )


def test_loading_a_missing_file_names_the_artifact(tmp_path):
    artifact = ArtifactFactory.build(
        "clusters", path=tmp_path, name="hdbscan", columns=[], indices=[]
    )

    with pytest.raises(DataError, match="hdbscan"):
        ParquetClient.load(artifact)


def test_saving_something_that_is_not_a_frame_is_refused(tmp_path):
    artifact = ArtifactFactory.build(
        "clusters", path=tmp_path, name="c", columns=[], indices=[]
    )

    with pytest.raises(TypeError, match="DataFrame"):
        ParquetClient.save(artifact, {"x": [1]})  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "saved",
    [
        pd.DataFrame({"text": ["t2", "t0", "t1"]}, index=[2, 0, 1]),
        pd.DataFrame({"text": ["t2", "t0", "t1"]}, index=[10, 20, 30]),
    ],
    ids=["shuffled", "filtered"],
)
def test_file_saved_with_its_own_index_is_read_by_row_position(tmp_path, saved):
    artifact = ArtifactFactory.build("clusters", path=tmp_path / "t.parquet", name="t")
    saved.to_parquet(artifact.path)

    loaded = ParquetClient.load(artifact)

    assert (loaded.index.tolist(), loaded["text"].tolist()) == (
        [0, 1, 2],
        ["t2", "t0", "t1"],
    )


def test_named_index_of_a_file_is_kept_as_a_column(tmp_path):
    artifact = ArtifactFactory.build("clusters", path=tmp_path / "t.parquet", name="t")
    frame = pd.DataFrame({"text": ["a", "b"]}, index=pd.Index([7, 9], name="msg_id"))
    frame.to_parquet(artifact.path)

    loaded = ParquetClient.load(artifact)

    assert loaded.to_dict("list") == {"msg_id": [7, 9], "text": ["a", "b"]}


def test_saving_leaves_no_partial_file_behind(tmp_path):
    artifact = ArtifactFactory.build("clusters", path=tmp_path / "t.parquet", name="t")

    ParquetClient.save(artifact, pd.DataFrame({"a": [1]}))

    assert [p.name for p in tmp_path.iterdir()] == ["t.parquet"]
