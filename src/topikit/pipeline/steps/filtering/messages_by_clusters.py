"""`messages_by_clusters_filtering` step: keeps messages of chosen clusters."""

from attrs import define
from pydantic import Field

from nuikit.config import Schema
from nuikit.errors import ConfigError

from topikit.pipeline.artifacts import ArtifactKey, ClustersArtifact, MessagesArtifact
from topikit.pipeline.artifacts.types.dataframes import read_links
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.steps.base import FilteringProcessor, ProcessorOutput
from topikit.pipeline.steps.base_config import (
    AugmentationProcessorConfig,
    artifact_input,
)
from topikit.pipeline.steps.factory import ProcessorFactory


class MessagesByClustersFilteringConfig(AugmentationProcessorConfig):
    """Settings of the `messages_by_clusters_filtering` step."""

    clusters_query: str = Field(
        description="pandas query over the clusters table, such as `cluster_id != -1`"
    )

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        messages: str = artifact_input(MessagesArtifact, primary=True)
        clusters: str = artifact_input(ClustersArtifact)

    input_artifacts: InputArtifacts


@ProcessorFactory.register("messages_by_clusters_filtering")  # Outermost.
@define
class MessagesByClustersFiltering(
    FilteringProcessor[MessagesByClustersFilteringConfig]
):
    """Step that registers the messages whose cluster matches a query."""

    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]:
        _, messages_df = context.artifact_manager.get_artifact(
            input_keys["messages"], return_data=True
        )
        clusters_art, clusters_df = context.artifact_manager.get_artifact(
            input_keys["clusters"],
            return_data=True,
            align_with=input_keys["messages"],
        )

        try:
            kept_clusters = clusters_df.query(self.config.clusters_query)["cluster_id"]
        except Exception as e:
            raise ConfigError(
                f"step {self.name}: clusters_query `{self.config.clusters_query}` "
                f"cannot be read: {e}; the clusters table has the columns "
                f"{', '.join(map(str, clusters_df.columns))}"
            ) from e
        links = read_links(messages_df, clusters_art.link_name)
        mask = links["id"].isin(kept_clusters.to_numpy()).to_numpy()
        kept = messages_df.index[mask].tolist()

        self.collect_metadata("in_messages", len(messages_df))
        self.collect_metadata("out_messages", len(kept))
        self.collect_metadata("filtered_ratio", len(kept) / len(messages_df))
        return ProcessorOutput(data=kept), context
