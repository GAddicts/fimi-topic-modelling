"""`umap_dimred` writes reduced embeddings aligned with the messages it was given."""

from typing import Any

import joblib
import numpy as np
from attrs import define

from topikit.artifacts import ArtifactKey
from topikit.processors.factory import ProcessorFactory

STEP = {
    "kind": "umap_dimred",
    "name": "umap",
    "use_gpu": False,
    "input_artifacts": {"messages": "etl_output", "embeddings": "minilm"},
}


@define
class _FirstColumn:
    """Reducer that keeps the first column, standing in for a fitted UMAP."""

    def fit_transform(self, embeddings):
        return embeddings[:, :1]


def test_reduced_embeddings_are_linked_to_the_messages_and_the_model_is_saved(embedded):
    step: Any = ProcessorFactory.from_config(STEP)
    step._model = _FirstColumn()

    context = step.execute(embedded)
    step.save(context)

    _, reduced = context.artifact_manager.get_artifact(
        ArtifactKey("embeddings", "umap"),
        return_data=True,
        align_with=ArtifactKey("messages", "etl_output"),
    )
    saved = joblib.load(context.working_dir / "umap" / "model.joblib")
    assert (reduced.shape, np.round(reduced[3:, 0]).tolist(), type(saved)) == (
        (6, 1),
        [5.0, 5.0, 5.0],
        _FirstColumn,
    )


def test_saving_before_the_step_ran_writes_nothing(embedded):
    step: Any = ProcessorFactory.from_config(STEP)

    step.save(embedded)

    assert not (embedded.working_dir / "umap").exists()
