"""A step config resolves the artifacts it reads and writes from its declarations."""

import pytest

from nuikit.config import Schema

from topikit.pipeline.artifacts import ArtifactKey, EmbeddingsArtifact, MessagesArtifact
from topikit.pipeline.steps.base_config import (
    AugmentationProcessorConfig,
    TransformationProcessorConfig,
    artifact_input,
)


class _Inputs(Schema):
    messages: str = artifact_input(MessagesArtifact, primary=True)
    embeddings: str = artifact_input(EmbeddingsArtifact)


class _AugmentConfig(AugmentationProcessorConfig):
    input_artifacts: _Inputs


class _TransformConfig(TransformationProcessorConfig):
    output_artifact_type = EmbeddingsArtifact
    input_artifacts: _Inputs


INPUTS = {"input_artifacts": {"messages": "etl_output", "embeddings": "minilm"}}


def test_input_keys_pair_each_declared_kind_with_the_configured_name():
    config = _AugmentConfig.model_validate({"kind": "k", "name": "step", **INPUTS})

    assert (config.get_input_keys(), config.get_primary_input()) == (
        {
            "messages": ArtifactKey("messages", "etl_output"),
            "embeddings": ArtifactKey("embeddings", "minilm"),
        },
        "messages",
    )


def test_augmentation_output_has_the_primary_inputs_kind_and_the_steps_name():
    config = _AugmentConfig.model_validate({"kind": "k", "name": "step", **INPUTS})

    assert config.get_output_key() == ArtifactKey("messages", "step")


def test_transformation_output_has_the_declared_kind_and_the_steps_name():
    config = _TransformConfig.model_validate({"kind": "k", "name": "umap", **INPUTS})

    assert config.get_output_key() == ArtifactKey("embeddings", "umap")


def test_config_without_a_primary_input_is_refused_when_defined():
    class NoPrimary(Schema):
        messages: str = artifact_input(MessagesArtifact)

    with pytest.raises(TypeError, match="exactly one field"):

        class _Config(AugmentationProcessorConfig):
            input_artifacts: NoPrimary


def test_input_declared_without_artifact_input_is_refused_when_defined():
    class Plain(Schema):
        messages: str

    with pytest.raises(TypeError, match="artifact_input"):

        class _Config(AugmentationProcessorConfig):
            input_artifacts: Plain


def test_transformation_without_an_output_type_is_refused_when_defined():
    with pytest.raises(TypeError, match="output_artifact_type"):

        class _Config(TransformationProcessorConfig):
            input_artifacts: _Inputs
