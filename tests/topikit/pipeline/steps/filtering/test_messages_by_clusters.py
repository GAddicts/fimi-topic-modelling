"""`messages_by_clusters_filtering` keeps the messages of the clusters a query picks."""

import pytest

from nuikit.errors import ConfigError

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.steps.factory import ProcessorFactory


def test_messages_of_clusters_that_fail_the_query_are_left_out(clustered):
    step = ProcessorFactory.from_config(
        {
            "kind": "messages_by_clusters_filtering",
            "name": "noise_filter",
            "clusters_query": "cluster_id != -1 and count > 2",
            "input_artifacts": {"messages": "etl_output", "clusters": "hdbscan"},
        }
    )
    collector = MetadataCollector()
    step.set_metadata_collector(collector)

    context = step.execute(clustered)

    _, kept = context.artifact_manager.get_artifact(
        ArtifactKey("messages", "noise_filter"), return_data=True
    )
    assert (kept["text"].tolist(), collector.get_for_processor("noise_filter")) == (
        ["red apple", "green apple", "ripe apple"],
        {"in_messages": 6, "out_messages": 3, "filtered_ratio": 0.5},
    )


def test_query_over_a_column_the_clusters_lack_names_the_columns_there_are(clustered):
    step = ProcessorFactory.from_config(
        {
            "kind": "messages_by_clusters_filtering",
            "name": "kept",
            "clusters_query": "topic == 'x'",
            "input_artifacts": {"messages": "etl_output", "clusters": "hdbscan"},
        }
    )

    with pytest.raises(ConfigError, match="columns cluster_id, count"):
        step.execute(clustered)
