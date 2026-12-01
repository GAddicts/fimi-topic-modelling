"""`hdbscan_clustering` step: clusters embeddings with HDBSCAN, on GPU with cuML."""

from typing import Any, ClassVar, Literal

import numpy as np
import structlog
from attrs import define, field
from pydantic import Field
lazy import cuml  # pyright: ignore[reportMissingImports]
lazy import cupy as cp  # pyright: ignore[reportMissingImports]
lazy import hdbscan
lazy import joblib
lazy import pandas as pd

from nuikit.config import Schema

from topikit.pipeline.artifacts import (
    ArtifactKey,
    ClustersArtifact,
    EmbeddingsArtifact,
    MessagesArtifact,
)
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.steps.base import ProcessorOutput, TransformationProcessor
from topikit.pipeline.steps.base_config import (
    TransformationProcessorConfig,
    artifact_input,
)
from topikit.pipeline.steps.factory import ProcessorFactory

log = structlog.stdlib.get_logger()


class HDBSCANClusteringConfig(TransformationProcessorConfig):
    """Settings of the `hdbscan_clustering` step."""

    output_artifact_type: ClassVar = ClustersArtifact

    min_cluster_size: int = Field(default=4, ge=2)
    min_samples: int = Field(default=2, ge=1)
    metric: str = "euclidean"
    cluster_selection_method: Literal["eom", "leaf"] = Field(
        default="eom", description="eom|leaf"
    )
    use_gpu: bool = Field(
        default=True, description="true: cuML when it imports, else hdbscan"
    )

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        messages: str = artifact_input(MessagesArtifact, primary=True)
        embeddings: str = artifact_input(EmbeddingsArtifact)

    input_artifacts: InputArtifacts


@ProcessorFactory.register("hdbscan_clustering")  # Outermost: attrs replaces the class.
@define
class HDBSCANClustering(TransformationProcessor[HDBSCANClusteringConfig]):
    """Step that writes a table of clusters and links each message to its cluster."""

    extra: ClassVar[str | None] = "hdbscan"
    requires: ClassVar[tuple[str, ...]] = ("hdbscan",)

    _model: Any = field(default=None, init=False)
    _gpu: bool | None = field(default=None, init=False)

    @property
    def _use_gpu(self) -> bool:
        if self._gpu is None:
            self._gpu = self.config.use_gpu and _cuml_works()
        return self._gpu

    @property
    def model(self) -> Any:
        """The HDBSCAN model, built on first use."""
        if self._model is None:
            params = {
                "min_cluster_size": self.config.min_cluster_size,
                "min_samples": self.config.min_samples,
                "metric": self.config.metric,
                "cluster_selection_method": self.config.cluster_selection_method,
            }
            log.info("model_initializing", gpu=self._use_gpu, **params)
            backend = cuml.cluster.HDBSCAN if self._use_gpu else hdbscan.HDBSCAN
            self._model = backend(**params, prediction_data=True)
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
        log.info("points_clustering", n_points=len(embeddings))

        predictions, probabilities = self._fit_predict(embeddings)
        counts = pd.Series(predictions, name="cluster_id").value_counts()
        clusters_df = counts.reset_index(name="count")

        self._collect_cluster_metadata(predictions)
        links = [
            {"id": int(cluster_id), "proba": float(proba)}
            for cluster_id, proba in zip(predictions, probabilities, strict=True)
        ]
        return ProcessorOutput(data=clusters_df, link_metadata=links), context

    def _fit_predict(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.model.fit(embeddings)
        if self._use_gpu:
            # `cuML` exposes labels and probabilities as attributes after the fit.
            return (
                cp.asnumpy(self.model.labels_),
                cp.asnumpy(self.model.probabilities_),
            )
        # Predicting the fitted points again keeps the CPU path like inference.
        predicted = hdbscan.approximate_predict(self.model, embeddings)
        return predicted[0], predicted[1]

    def _collect_cluster_metadata(self, cluster_labels: np.ndarray) -> None:
        n_noise = int(np.sum(cluster_labels == -1))
        # Label -1 is noise, not a cluster.
        n_clusters = len(np.unique(cluster_labels[cluster_labels >= 0]))
        self.collect_metadata("n_clusters", n_clusters)
        self.collect_metadata("n_noise", n_noise)
        self.collect_metadata("noise_ratio", n_noise / len(cluster_labels))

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
