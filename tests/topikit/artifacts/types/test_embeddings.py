"""An embeddings artifact returns its own rows, then the ones a parent links to."""

import numpy as np

from topikit.artifacts import ArtifactFactory


def test_data_is_cut_to_the_artifacts_rows_then_ordered_by_link_ids(tmp_path):
    data = np.arange(8.0).reshape(4, 2)
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=tmp_path, name="e", data=data, indices=[1, 2, 3]
    )

    assert (artifact.get_data().tolist(), artifact.get_data(ids=[2, 0]).tolist()) == (
        data[1:].tolist(),
        [[6.0, 7.0], [2.0, 3.0]],
    )
