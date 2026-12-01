"""The NumPy client round-trips arrays and reports a missing file as a data error."""

import numpy as np
import pytest

from nuikit.errors import DataError

from topikit.pipeline.artifacts import ArtifactFactory
from topikit.pipeline.artifacts.clients import NumpyClient


def test_saved_array_loads_back_and_slices_by_row(tmp_path):
    artifact = ArtifactFactory.build("embeddings", path=tmp_path / "a" / "b", name="e")
    data = np.arange(6.0).reshape(3, 2)

    NumpyClient.save(artifact, data)
    loaded = NumpyClient.load(artifact)

    assert (loaded.tolist(), NumpyClient.slice(loaded, [2, 0]).tolist()) == (
        data.tolist(),
        [[4.0, 5.0], [0.0, 1.0]],
    )


def test_loading_a_missing_file_names_the_artifact(tmp_path):
    artifact = ArtifactFactory.build("embeddings", path=tmp_path, name="minilm")

    with pytest.raises(DataError, match="minilm"):
        NumpyClient.load(artifact)


def test_saving_something_that_is_not_an_array_is_refused(tmp_path):
    artifact = ArtifactFactory.build("embeddings", path=tmp_path, name="e")

    with pytest.raises(TypeError, match="ndarray"):
        NumpyClient.save(artifact, [[1.0]])  # pyright: ignore[reportArgumentType]
