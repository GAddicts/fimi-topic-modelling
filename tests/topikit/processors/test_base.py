"""The step bases store what `process` returns: in place, as a subset or as a child."""

from typing import ClassVar

import numpy as np
import pytest
from attrs import define

from nuikit.config import Schema
from nuikit.errors import ConfigError

from topikit.artifacts import ArtifactKey, EmbeddingsArtifact, MessagesArtifact
from topikit.collectors import MetadataCollector
from topikit.processors.base import (
    FilteringProcessor,
    ProcessorOutput,
    TransformationProcessor,
)
from topikit.processors.base_config import (
    AugmentationProcessorConfig,
    TransformationProcessorConfig,
    artifact_input,
)


class _Inputs(Schema):
    messages: str = artifact_input(MessagesArtifact, primary=True)


class _FilterConfig(AugmentationProcessorConfig):
    input_artifacts: _Inputs


class _TransformConfig(TransformationProcessorConfig):
    output_artifact_type = EmbeddingsArtifact
    input_artifacts: _Inputs


@define
class _KeepOdd(FilteringProcessor[_FilterConfig]):
    kind: ClassVar[str] = "keep_odd"

    def process(self, input_keys, output_key, context):
        return ProcessorOutput(data=[1, 3, 5]), context


@define
class _Ones(TransformationProcessor[_TransformConfig]):
    kind: ClassVar[str] = "ones"

    def process(self, input_keys, output_key, context):
        links = [{"id": i} for i in range(6)]
        return ProcessorOutput(data=np.ones((6, 2)), link_metadata=links), context


@define
class _NeedsMissing(_Ones):
    extra: ClassVar[str | None] = "gpu"
    requires: ClassVar[tuple[str, ...]] = ("a_module_nobody_installed",)


INPUTS = {"input_artifacts": {"messages": "etl_output"}}


def test_transformation_writes_its_output_under_its_name_and_links_the_primary(context):
    step = _Ones(
        _TransformConfig.model_validate({"kind": "ones", "name": "ones", **INPUTS})
    )

    context = step.execute(context)

    manager = context.artifact_manager
    artifact, data = manager.get_artifact(
        ArtifactKey("embeddings", "ones"),
        return_data=True,
        align_with=ArtifactKey("messages", "etl_output"),
    )
    assert (artifact.path, data.shape) == (
        context.working_dir / "ones" / "embeddings.npy",
        (6, 2),
    )


def test_filtering_registers_the_kept_rows_as_a_table_of_the_steps_name(context):
    step = _KeepOdd(
        _FilterConfig.model_validate({"kind": "keep_odd", "name": "odd", **INPUTS})
    )

    context = step.execute(context)

    _, kept = context.artifact_manager.get_artifact(
        ArtifactKey("messages", "odd"), return_data=True
    )
    assert kept.index.tolist() == [1, 3, 5]


def test_step_whose_module_is_missing_names_the_extra_to_install():
    config = _TransformConfig.model_validate(
        {"kind": "ones", "name": "reduce", **INPUTS}
    )

    with pytest.raises(ConfigError, match="uv sync --extra gpu"):
        _NeedsMissing(config)


def test_step_reports_metadata_under_its_name_once_it_has_a_collector():
    step = _Ones(
        _TransformConfig.model_validate({"kind": "ones", "name": "ones", **INPUTS})
    )
    collector = MetadataCollector()

    step.collect_metadata("ignored", 1)
    step.set_metadata_collector(collector)
    step.collect_metadata("n", 2)

    assert collector.get_all() == {"ones": {"n": 2}}
