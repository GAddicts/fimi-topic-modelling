"""`messages_by_link_filtering` step: keeps messages whose link passes a query."""

from attrs import define
from pydantic import Field
lazy import pandas as pd

from nuikit.config import Schema
from nuikit.errors import ConfigError

from topikit.pipeline.artifacts import ArtifactKey, MessagesArtifact
from topikit.pipeline.artifacts.types.dataframes import read_links
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.steps.base import FilteringProcessor, ProcessorOutput
from topikit.pipeline.steps.base_config import (
    AugmentationProcessorConfig,
    artifact_input,
)
from topikit.pipeline.steps.factory import ProcessorFactory


class MessagesByLinkFilteringConfig(AugmentationProcessorConfig):
    """Settings of the `messages_by_link_filtering` step."""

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

        if self.config.link_name not in df:
            raise ConfigError(
                f"step {self.name}: the messages have no link column "
                f"{self.config.link_name}; they have "
                f"{', '.join(c for c in map(str, df.columns) if ':' in c) or 'none'}"
            )
        links = read_links(df, self.config.link_name)
        try:
            mask = links.eval(self.config.query)
        except Exception as e:
            raise ConfigError(
                f"step {self.name}: query `{self.config.query}` cannot be read: {e}; "
                f"the link has the fields {', '.join(map(str, links.columns))}"
            ) from e
        if not (isinstance(mask, pd.Series) and mask.dtype == bool):
            raise ConfigError(
                f"step {self.name}: query `{self.config.query}` must give true or "
                "false per message, such as `proba > 0.5`"
            )
        kept = df.index[mask.to_numpy()].tolist()

        self.collect_metadata("in_messages", len(df))
        self.collect_metadata("out_messages", len(kept))
        self.collect_metadata("filtered_ratio", len(kept) / len(df))
        return ProcessorOutput(data=kept), context
