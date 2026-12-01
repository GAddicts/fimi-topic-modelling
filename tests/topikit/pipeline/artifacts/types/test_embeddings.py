"""An embeddings artifact returns its own rows, then the ones a parent links to."""

import numpy as np
import pytest

from nuikit.errors import DataError

from topikit.pipeline.artifacts import ArtifactFactory


def test_data_is_cut_to_the_artifacts_rows_then_ordered_by_link_ids(tmp_path):
    data = np.arange(8.0).reshape(4, 2)
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=tmp_path, name="e", data=data, indices=[1, 2, 3]
    )

    assert (artifact.get_data().tolist(), artifact.get_data(ids=[2, 0]).tolist()) == (
        data[1:].tolist(),
        [[6.0, 7.0], [2.0, 3.0]],
    )


def test_link_to_a_row_the_array_does_not_have_is_a_data_error(tmp_path):
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=tmp_path / "e", name="e", data=np.ones((2, 1))
    )

    with pytest.raises(DataError, match="names row 5"):
        artifact.get_data(ids=[0, 5])
