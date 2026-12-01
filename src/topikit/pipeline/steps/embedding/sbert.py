"""`sbert_embedding` step: embeds messages with a Sentence-BERT model."""

from typing import Any, ClassVar, Literal

import structlog
from attrs import define, field
from pydantic import Field, PositiveInt
lazy from sentence_transformers import SentenceTransformer

from nuikit.config import Schema
from nuikit.errors import DataError

from topikit.pipeline.artifacts import ArtifactKey, EmbeddingsArtifact, MessagesArtifact
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.steps.base import ProcessorOutput, TransformationProcessor
from topikit.pipeline.steps.base_config import (
    TransformationProcessorConfig,
    artifact_input,
)
from topikit.pipeline.steps.factory import ProcessorFactory

log = structlog.stdlib.get_logger()


class SBERTEmbeddingConfig(TransformationProcessorConfig):
    """Settings of the `sbert_embedding` step."""

    output_artifact_type: ClassVar = EmbeddingsArtifact

    model_name: str = Field(description="Hugging Face Hub id, or a local folder")
    model_revision: str | None = Field(
        description="commit of model_name on the Hub; null: the latest, which can "
        "change between runs; set null for a local folder"
    )
    batch_size: PositiveInt = 32
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu", description="cpu|cuda|mps"
    )
    show_progress: bool = True

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        messages: str = artifact_input(MessagesArtifact, primary=True)

    input_artifacts: InputArtifacts


@ProcessorFactory.register("sbert_embedding")  # Outermost: attrs replaces the class.
@define
class SBERTEmbedding(TransformationProcessor[SBERTEmbeddingConfig]):
    """Step that writes one embedding per message."""

    extra: ClassVar[str | None] = "sbert"
    requires: ClassVar[tuple[str, ...]] = ("sentence_transformers",)

    _model: Any = field(default=None, init=False)

    @property
    def model(self) -> SentenceTransformer:
        """The model, loaded on first use."""
        if self._model is None:
            log.info("model_loading", model=self.config.model_name)
            self._model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
                revision=self.config.model_revision,
            )
        return self._model

    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]:
        artifact, df = context.artifact_manager.get_artifact(
            input_keys["messages"], return_data=True
        )
        texts = df[artifact.config.text_column].tolist()
        n_not_text = sum(not isinstance(text, str) for text in texts)
        if n_not_text:
            raise DataError(
                f"step {self.name}: {n_not_text} of {len(texts)} messages have no "
                f"text in column {artifact.config.text_column}; drop them from "
                f"{artifact.path}"
            )
        log.info("texts_encoding", n_texts=len(texts), model=self.config.model_name)

        embeddings = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=self.config.show_progress,
            convert_to_numpy=True,
        )

        self.collect_metadata("num_embeddings", len(embeddings))
        self.collect_metadata("embedding_dim", embeddings.shape[1])
        self.collect_metadata("model_name", self.config.model_name)
        output = ProcessorOutput(
            data=embeddings, link_metadata=[{"id": i} for i in range(len(texts))]
        )
        return output, context
