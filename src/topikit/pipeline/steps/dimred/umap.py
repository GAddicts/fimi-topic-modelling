"""`umap_dimred` step: reduces embeddings with UMAP, on GPU when cuML is there."""

from typing import Any, ClassVar

import structlog
from attrs import define, field
from pydantic import Field
lazy import cuml  # pyright: ignore[reportMissingImports]
lazy import cupy as cp  # pyright: ignore[reportMissingImports]
lazy import joblib
lazy from umap.umap_ import UMAP

from nuikit.config import Schema

from topikit.pipeline.artifacts import ArtifactKey, EmbeddingsArtifact, MessagesArtifact
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.steps.base import ProcessorOutput, TransformationProcessor
from topikit.pipeline.steps.base_config import (
    TransformationProcessorConfig,
    artifact_input,
)
from topikit.pipeline.steps.factory import ProcessorFactory

log = structlog.stdlib.get_logger()


class UMAPDimReductionConfig(TransformationProcessorConfig):
    """Settings of the `umap_dimred` step."""

    output_artifact_type: ClassVar = EmbeddingsArtifact

    n_neighbors: int = Field(default=10, ge=2)
    n_components: int = Field(default=100, ge=2)
    min_dist: float = Field(default=0.1, ge=0.0, le=1.0)
    metric: str = "cosine"
    random_state: int | None = Field(
        default=42,
        description="recipes pass the run's seed; null: umap-learn uses every core, "
        "and the clusters differ from run to run",
    )
    use_gpu: bool = Field(
        default=True, description="true: cuML when it imports, else umap-learn"
    )

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        messages: str = artifact_input(MessagesArtifact, primary=True)
        embeddings: str = artifact_input(EmbeddingsArtifact)

    input_artifacts: InputArtifacts


@ProcessorFactory.register("umap_dimred")  # Outermost: attrs replaces the class.
@define
class UMAPDimReduction(TransformationProcessor[UMAPDimReductionConfig]):
    """Step that writes embeddings of lower dimension."""

    extra: ClassVar[str | None] = "umap"
    requires: ClassVar[tuple[str, ...]] = ("umap",)

    _model: Any = field(default=None, init=False)
    _gpu: bool | None = field(default=None, init=False)

    @property
    def _use_gpu(self) -> bool:
        if self._gpu is None:
            self._gpu = self.config.use_gpu and _cuml_works()
        return self._gpu

    @property
    def model(self) -> Any:
        """The UMAP model, built on first use."""
        if self._model is None:
            params = {
                "n_neighbors": self.config.n_neighbors,
                "n_components": self.config.n_components,
                "min_dist": self.config.min_dist,
                "metric": self.config.metric,
                "random_state": self.config.random_state,
            }
            log.info("model_initializing", gpu=self._use_gpu, **params)
            if self._use_gpu:
                self._model = cuml.UMAP(**params)
            else:
                # A seeded umap-learn runs on one core; saying so keeps it quiet.
                n_jobs = -1 if self.config.random_state is None else 1
                self._model = UMAP(**params, n_jobs=n_jobs)
        return self._model

    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]:
        _, embeddings = context.artifact_manager.get_artifact(
            input_keys["embeddings"],
            return_data=True,
            align_with=input_keys["messages"],
        )
        log.info("embeddings_reducing", shape=embeddings.shape, gpu=self._use_gpu)

        reduced = self.model.fit_transform(embeddings)
        if self._use_gpu:
            reduced = cp.asnumpy(reduced)

        self.collect_metadata("backend", "cuml" if self._use_gpu else "cpu")
        self.collect_metadata("output_shape", reduced.shape)
        output = ProcessorOutput(
            data=reduced, link_metadata=[{"id": i} for i in range(embeddings.shape[0])]
        )
        return output, context

    def save(self, context: ProcessingContext) -> None:
        if self._model is None:
            log.warning("model_not_saved", reason="not fitted")
            return
        model_path = context.working_dir / self.name / "model.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, model_path)
        self.collect_metadata("model_path", model_path)


def _cuml_works() -> bool:
    """Return whether cuML and CuPy import; an install without CUDA does not."""
    try:
        _ = cuml.__name__, cp.__name__
    except ImportError, OSError:
        return False
    return True
