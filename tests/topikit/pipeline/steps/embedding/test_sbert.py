"""`sbert_embedding` writes one vector per message, in message order."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
from attrs import define, field
from pydantic import ValidationError

from nuikit.errors import DataError

from topikit.pipeline.artifacts import ArtifactKey, ArtifactManager
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.steps.factory import ProcessorFactory


@define
class _LengthEncoder:
    """Encoder whose vector for a text is its length, twice."""

    batch_sizes: list[int] = field(factory=list)

    def encode(self, texts, *, batch_size, show_progress_bar, convert_to_numpy):
        self.batch_sizes.append(batch_size)
        return np.array([[len(text), len(text)] for text in texts], dtype=float)


STEP = {
    "kind": "sbert_embedding",
    "name": "minilm",
    "model_name": "org/model",
    "model_revision": "0" * 40,
    "batch_size": 4,
    "input_artifacts": {"messages": "etl_output"},
}


def test_each_message_is_linked_to_the_embedding_of_its_text(context):
    step: Any = ProcessorFactory.from_config(STEP)
    encoder = _LengthEncoder()
    step._model = encoder
    collector = MetadataCollector()
    step.set_metadata_collector(collector)

    context = step.execute(context)

    _, embeddings = context.artifact_manager.get_artifact(
        ArtifactKey("embeddings", "minilm"),
        return_data=True,
        align_with=ArtifactKey("messages", "etl_output"),
    )
    assert (embeddings[:, 0].tolist(), encoder.batch_sizes) == (
        [9.0, 11.0, 10.0, 8.0, 8.0, 7.0],
        [4],
    )
    assert collector.get_for_processor("minilm") == {
        "num_embeddings": 6,
        "embedding_dim": 2,
        "model_name": "org/model",
    }


def test_model_named_without_its_revision_is_refused():
    unpinned = {k: v for k, v in STEP.items() if k != "model_revision"}

    with pytest.raises(ValidationError, match="model_revision"):
        ProcessorFactory.from_config(unpinned)


def test_message_without_text_is_a_data_error_naming_the_column(tmp_path, context):
    artifact, _ = context.artifact_manager.get_artifact(
        ArtifactKey("messages", "etl_output")
    )
    pd.DataFrame({"text": ["a", None]}).to_parquet(artifact.path, index=False)
    restored = ArtifactManager.restore(
        {"messages": [{"name": "etl_output", "path": artifact.path}]}
    )
    context.artifact_manager = restored
    step: Any = ProcessorFactory.from_config(STEP)
    step._model = _LengthEncoder()

    with pytest.raises(DataError, match="1 of 2 messages have no text"):
        step.execute(context)
