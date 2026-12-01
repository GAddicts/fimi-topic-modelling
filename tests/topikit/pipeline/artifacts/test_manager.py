"""The artifact manager links children to parent rows and aligns data with them."""

import numpy as np
import pandas as pd
import pytest

from nuikit.errors import ConfigError

from topikit.pipeline.artifacts import ArtifactFactory, ArtifactKey, ArtifactManager

MESSAGES = ArtifactKey("messages", "etl_output")
EMBEDDINGS = ArtifactKey("embeddings", "minilm")


def test_registering_with_a_parent_adds_a_link_column_to_the_parent(embedded):
    _, messages = embedded.artifact_manager.get_artifact(MESSAGES, return_data=True)

    assert messages["minilm:embeddings"].tolist()[:2] == [{"id": 0}, {"id": 1}]


def test_parent_without_link_metadata_is_refused(context, tmp_path):
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=tmp_path, name="e", data=np.ones((6, 2))
    )

    with pytest.raises(ValueError, match="link_metadata is required"):
        context.artifact_manager.register(artifact, parent_key=MESSAGES)


def test_link_metadata_without_ids_is_refused(context, tmp_path):
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=tmp_path, name="e", data=np.ones((6, 2))
    )

    with pytest.raises(ValueError, match="needs an id"):
        context.artifact_manager.register(
            artifact, parent_key=MESSAGES, link_metadata=[{"row": 0}] * 6
        )


def test_parent_that_is_not_a_table_is_refused(embedded, tmp_path):
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=tmp_path, name="umap", data=np.ones((6, 2))
    )

    with pytest.raises(TypeError, match="must be a table"):
        embedded.artifact_manager.register(
            artifact, parent_key=EMBEDDINGS, link_metadata=[{"id": 0}] * 6
        )


def test_data_aligned_with_a_subset_follows_the_subsets_rows(embedded):
    manager = embedded.artifact_manager
    messages, _ = manager.get_artifact(MESSAGES)
    manager.register(ArtifactFactory.clone(messages, name="cars", indices=[3, 5]))

    _, points = manager.get_artifact(
        EMBEDDINGS, return_data=True, align_with=ArtifactKey("messages", "cars")
    )

    assert points.tolist() == [[5.0, 5.0], [5.0, 5.1]]


def test_aligning_with_a_table_the_artifact_is_not_linked_to_is_a_config_error(
    embedded, tmp_path
):
    path = tmp_path / "other.parquet"
    pd.DataFrame({"text": ["a"]}).to_parquet(path, index=False)
    manager = embedded.artifact_manager
    manager.register(
        ArtifactFactory.build_and_load("messages", path=path, name="other")[0]
    )

    with pytest.raises(ConfigError, match="not linked"):
        manager.get_artifact(
            EMBEDDINGS, return_data=True, align_with=ArtifactKey("messages", "other")
        )


def test_newest_artifact_wins_when_a_name_is_registered_twice(embedded):
    manager = embedded.artifact_manager
    messages, _ = manager.get_artifact(MESSAGES)
    manager.register(ArtifactFactory.clone(messages, indices=[0]))

    found, _ = manager.get_artifact(MESSAGES)

    assert found.config.indices == [0]


def test_unknown_name_lists_the_artifacts_of_that_kind(embedded):
    with pytest.raises(ConfigError, match="registered: minilm"):
        embedded.artifact_manager.get_artifact(ArtifactKey("embeddings", "umap"))


def test_serialized_manager_restores_the_same_artifacts(embedded):
    serialized = embedded.artifact_manager.serialize()

    restored = ArtifactManager.restore(serialized)

    assert (restored.serialize(), serialized["embeddings"][0]["kind"]) == (
        serialized,
        "embeddings",
    )


def test_aligning_with_a_table_that_has_unlinked_rows_is_a_config_error(embedded):
    manager = embedded.artifact_manager
    partial = ArtifactFactory.build_and_save(
        "embeddings",
        path=embedded.working_dir / "partial",
        name="partial",
        data=np.ones((2, 1)),
    )
    manager.register(partial)
    links = [None, None, {"id": 0}, {"id": 1}, None, None]
    manager.get_table(MESSAGES).add_columns(
        {"embeddings": links}, processor_name="partial"
    )

    with pytest.raises(ConfigError, match="4 of 6 rows"):
        manager.get_artifact(
            ArtifactKey("embeddings", "partial"), return_data=True, align_with=MESSAGES
        )


def test_artifact_whose_links_are_refused_is_not_registered(context):
    manager = context.artifact_manager
    artifact = ArtifactFactory.build_and_save(
        "embeddings", path=context.working_dir / "e", name="e", data=np.ones((6, 1))
    )

    with pytest.raises(ValueError, match="1 values for 6 rows"):
        manager.register(artifact, parent_key=MESSAGES, link_metadata=[{"id": 0}])

    registered = manager.keys()
    assert ArtifactKey("embeddings", "e") not in registered


def test_entry_listed_under_another_kind_is_refused(tmp_path):
    entry = {"kind": "messages", "name": "m", "path": tmp_path / "m.parquet"}

    with pytest.raises(ConfigError, match="listed under embeddings"):
        ArtifactManager.restore({"embeddings": [entry]})
