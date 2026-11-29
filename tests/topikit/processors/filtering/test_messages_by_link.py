"""`messages_by_link_filtering` keeps messages whose link fields pass an expression."""

from topikit.artifacts import ArtifactKey
from topikit.processors.factory import ProcessorFactory


def test_messages_whose_link_fails_the_query_are_left_out(clustered):
    step = ProcessorFactory.from_config(
        {
            "kind": "messages_by_link_filtering",
            "name": "cars",
            "link_name": "hdbscan:clusters",
            "query": "id == 1 and proba > 0.5",
            "input_artifacts": {"messages": "etl_output"},
        }
    )

    context = step.execute(clustered)

    _, kept = context.artifact_manager.get_artifact(
        ArtifactKey("messages", "cars"), return_data=True
    )
    assert kept["text"].tolist() == ["fast car", "slow car"]
