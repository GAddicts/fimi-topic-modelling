"""`umap_dimred` writes reduced embeddings aligned with the messages it was given."""

import importlib.util
from typing import Any

import joblib
import numpy as np
import pytest
from attrs import define

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.steps.factory import ProcessorFactory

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


def test_same_seed_gives_the_same_reduction_and_another_seed_a_different_one(embedded):
    rng = np.random.default_rng(0)
    points = rng.normal(size=(40, 8))

    def reduce(seed):
        step: Any = ProcessorFactory.from_config(
            {**STEP, "random_state": seed, "n_neighbors": 5, "n_components": 2}
        )
        return step.model.fit_transform(points)

    first, again, other = reduce(1), reduce(1), reduce(2)

    assert (np.array_equal(first, again), np.array_equal(first, other)) == (True, False)


@pytest.mark.skipif(importlib.util.find_spec("cuml") is not None, reason="has cuML")
def test_gpu_is_not_used_when_cuml_does_not_import():
    step: Any = ProcessorFactory.from_config({**STEP, "use_gpu": True})

    assert step._use_gpu is False
