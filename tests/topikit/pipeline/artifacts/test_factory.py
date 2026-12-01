"""The artifact factory names files after the kind and clones without copying data."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from nuikit.errors import ConfigError

from topikit.pipeline.artifacts import ArtifactFactory, ArtifactKey


def test_directory_path_gets_a_file_named_after_the_kind(tmp_path):
    artifact = ArtifactFactory.build(
        "embeddings", path=tmp_path / "minilm", name="minilm"
    )

    assert (artifact.path, artifact.key, artifact.link_name) == (
        tmp_path / "minilm" / "embeddings.npy",
        ArtifactKey("embeddings", "minilm"),
        "minilm:embeddings",
    )


def test_file_path_keeps_its_name_and_takes_the_clients_extension(tmp_path):
    artifact = ArtifactFactory.build("embeddings", path=tmp_path / "x.bin", name="e")

    assert artifact.path == tmp_path / "x.npy"


def test_unknown_kind_lists_the_registered_ones(tmp_path):
    with pytest.raises(ConfigError, match="clusters, embeddings, messages"):
        ArtifactFactory.build("tensors", path=tmp_path, name="t")


def test_saved_artifact_records_what_its_data_holds(tmp_path):
    frame = pd.DataFrame({"cluster_id": [0, 1]})

    artifact = ArtifactFactory.build_and_save(
        "clusters", path=tmp_path, name="c", data=frame
    )

    assert (
        artifact.path.is_file(),
        artifact.config.columns,
        artifact.config.indices,
    ) == (
        True,
        ["cluster_id"],
        [0, 1],
    )


def test_loaded_artifact_comes_with_its_data(tmp_path):
    np.save(tmp_path / "embeddings.npy", np.ones((2, 3)))

    artifact, data = ArtifactFactory.build_and_load(
        "embeddings", path=tmp_path, name="e"
    )

    assert (artifact.name, data.shape) == ("e", (2, 3))


def test_clone_shares_the_file_and_leaves_the_source_unchanged(tmp_path):
    source = ArtifactFactory.build_and_save(
        "clusters", path=tmp_path, name="all", data=pd.DataFrame({"cluster_id": [0, 1]})
    )

    subset = ArtifactFactory.clone(source, name="some", indices=[1])

    assert (subset.path, subset.name, subset.config.indices, source.config.indices) == (
        source.path,
        "some",
        [1],
        [0, 1],
    )


@pytest.mark.parametrize(
    "rows",
    [np.array([2, 0]), pd.Index([2, 0]), [np.int64(2), np.int64(0)]],
    ids=["array", "index", "numpy_ints"],
)
def test_clone_takes_rows_in_any_container_as_sorted_row_numbers(tmp_path, rows):
    source = ArtifactFactory.build_and_save(
        "clusters",
        path=tmp_path / "c",
        name="c",
        data=pd.DataFrame({"cluster_id": [5, 6, 7]}),
    )

    subset = ArtifactFactory.clone(source, name="s", indices=rows)

    assert (
        subset.config.indices,
        subset.config.model_dump(mode="json")["indices"],
    ) == (
        [0, 2],
        [0, 2],
    )


def test_clone_with_a_value_its_config_refuses_fails_at_once(tmp_path):
    source = ArtifactFactory.build_and_save(
        "clusters",
        path=tmp_path / "c",
        name="c",
        data=pd.DataFrame({"cluster_id": [5, 6]}),
    )

    with pytest.raises(ValidationError, match="a row twice"):
        ArtifactFactory.clone(source, indices=[0, 0])
