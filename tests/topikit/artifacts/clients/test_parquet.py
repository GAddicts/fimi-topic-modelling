"""The Parquet client round-trips frames and reports a missing file as a data error."""

import pandas as pd
import pytest

from nuikit.errors import DataError

from topikit.artifacts import ArtifactFactory
from topikit.artifacts.clients import ParquetClient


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
