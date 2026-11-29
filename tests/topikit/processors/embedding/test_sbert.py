"""`sbert_embedding` writes one vector per message, in message order."""

from typing import Any

import numpy as np
from attrs import define, field

from topikit.artifacts import ArtifactKey
from topikit.collectors import MetadataCollector
from topikit.processors.factory import ProcessorFactory


@define
class _LengthEncoder:
    """Encoder whose vector for a text is its length, twice."""

    batch_sizes: list[int] = field(factory=list)

    def encode(self, texts, *, batch_size, show_progress_bar, convert_to_numpy):
        self.batch_sizes.append(batch_size)
        return np.array([[len(text), len(text)] for text in texts], dtype=float)


def test_each_message_is_linked_to_the_embedding_of_its_text(context):
    step: Any = ProcessorFactory.from_config(
        {
            "kind": "sbert_embedding",
            "name": "minilm",
            "batch_size": 4,
            "input_artifacts": {"messages": "etl_output"},
        }
    )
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
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
    }
