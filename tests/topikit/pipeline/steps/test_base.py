"""The step bases store what `process` returns: in place, as a subset or as a child."""

from typing import ClassVar

import numpy as np
import pytest
from attrs import define
from pydantic import ValidationError

from nuikit.config import Schema
from nuikit.errors import DataError

from topikit.pipeline.artifacts import ArtifactKey, EmbeddingsArtifact, MessagesArtifact
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.steps.base import (
    FilteringProcessor,
    ProcessorOutput,
    TransformationProcessor,
)
from topikit.pipeline.steps.base_config import (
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
class _KeepNone(FilteringProcessor[_FilterConfig]):
    kind: ClassVar[str] = "keep_none"

    def process(self, input_keys, output_key, context):
        return ProcessorOutput(data=[]), context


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


def test_step_reports_the_modules_it_needs_that_are_not_installed():
    config = _TransformConfig.model_validate(
        {"kind": "ones", "name": "reduce", **INPUTS}
    )

    assert (
        _NeedsMissing(config).missing_modules(),
        _Ones(config).missing_modules(),
    ) == (
        ["a_module_nobody_installed"],
        [],
    )


def test_filter_that_keeps_no_rows_is_a_data_error_naming_the_step(context):
    step = _KeepNone(
        _FilterConfig.model_validate({"kind": "keep_none", "name": "none", **INPUTS})
    )

    with pytest.raises(DataError, match="step none keeps no messages"):
        step.execute(context)


@pytest.mark.parametrize("name", ["umap_0.1", "../x", "a:b", ""])
def test_step_name_that_is_not_a_plain_folder_name_is_refused(name):
    with pytest.raises(ValidationError, match="name"):
        _FilterConfig.model_validate({"kind": "keep_odd", "name": name, **INPUTS})


def test_step_reports_metadata_under_its_name_once_it_has_a_collector():
    step = _Ones(
        _TransformConfig.model_validate({"kind": "ones", "name": "ones", **INPUTS})
    )
    collector = MetadataCollector()

    step.collect_metadata("ignored", 1)
    step.set_metadata_collector(collector)
    step.collect_metadata("n", 2)

    assert collector.get_all() == {"ones": {"n": 2}}
