"""`messages_by_link_filtering` keeps messages whose link fields pass an expression."""

import pytest

from nuikit.errors import ConfigError

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.steps.factory import ProcessorFactory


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


STEP = {
    "kind": "messages_by_link_filtering",
    "name": "cars",
    "link_name": "hdbscan:clusters",
    "query": "id == 1",
    "input_artifacts": {"messages": "etl_output"},
}


@pytest.mark.parametrize(
    ("changed", "named"),
    [
        ({"query": "id"}, "true or false per message"),
        ({"query": "probability > 0.5"}, "fields id, proba"),
        ({"link_name": "kmeans:clusters"}, "hdbscan:clusters"),
    ],
    ids=["not_a_condition", "unknown_field", "unknown_link"],
)
def test_query_or_link_that_cannot_be_used_is_a_config_error(clustered, changed, named):
    step = ProcessorFactory.from_config({**STEP, **changed})

    with pytest.raises(ConfigError, match=named):
        step.execute(clustered)
