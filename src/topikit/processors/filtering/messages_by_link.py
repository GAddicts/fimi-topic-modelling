"""`messages_by_link_filtering` step: keeps messages whose link passes a query."""

from attrs import define
from pydantic import Field

from nuikit.config import Schema

from topikit.artifacts import ArtifactKey, MessagesArtifact
from topikit.artifacts.types.dataframes import read_links
from topikit.context import ProcessingContext
from topikit.processors.base import FilteringProcessor, ProcessorOutput
from topikit.processors.base_config import AugmentationProcessorConfig, artifact_input
from topikit.processors.factory import ProcessorFactory


class MessagesByLinkFilteringConfig(AugmentationProcessorConfig):
    """Settings of the `messages_by_link_filtering` step."""

    # TODO: validate the format here; a wrong name fails only when the step runs.
    link_name: str = Field(
        description="link column of the messages table, `<step name>:<artifact kind>`"
    )
    query: str = Field(
        description="pandas expression over the link's fields, such as `proba > 0.5`"
    )

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        messages: str = artifact_input(MessagesArtifact, primary=True)

    input_artifacts: InputArtifacts


@ProcessorFactory.register("messages_by_link_filtering")  # Outermost.
@define
class MessagesByLinkFiltering(FilteringProcessor[MessagesByLinkFilteringConfig]):
    """Step that registers the messages whose link to a child passes a query."""

    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]:
        _, df = context.artifact_manager.get_artifact(
            input_keys["messages"], return_data=True
        )

        mask = read_links(df, self.config.link_name).eval(self.config.query)
        kept = df.index[mask.to_numpy()].tolist()

        self.collect_metadata("in_messages", len(df))
        self.collect_metadata("out_messages", len(kept))
        self.collect_metadata("filtered_ratio", len(kept) / len(df))
        return ProcessorOutput(data=kept), context
