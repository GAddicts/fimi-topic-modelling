"""`hdbscan_clustering` finds groups of embeddings and links messages to them."""

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.artifacts.types.dataframes import read_links
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.steps.factory import ProcessorFactory


def test_two_tight_groups_become_two_clusters_linked_from_their_messages(embedded):
    step = ProcessorFactory.from_config(
        {
            "kind": "hdbscan_clustering",
            "name": "hdbscan",
            "min_cluster_size": 2,
            "min_samples": 1,
            "use_gpu": False,
            "input_artifacts": {"messages": "etl_output", "embeddings": "minilm"},
        }
    )
    collector = MetadataCollector()
    step.set_metadata_collector(collector)

    context = step.execute(embedded)
    step.save(context)

    manager = context.artifact_manager
    _, clusters = manager.get_artifact(
        ArtifactKey("clusters", "hdbscan"), return_data=True
    )
    _, messages = manager.get_artifact(
        ArtifactKey("messages", "etl_output"), return_data=True
    )
    labels = read_links(messages, "hdbscan:clusters")["id"].tolist()
    assert (
        sorted(clusters["count"]),
        len(set(labels[:3])),
        labels[0] != labels[3],
    ) == (
        [3, 3],
        1,
        True,
    )
    metadata = collector.get_for_processor("hdbscan")
    assert (metadata["n_clusters"], metadata["n_noise"], metadata["noise_ratio"]) == (
        2,
        0,
        0.0,
    )
    assert (context.working_dir / "hdbscan" / "model.joblib").is_file()
