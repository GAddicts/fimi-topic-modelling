"""The pipeline runs enabled steps in order, times them and checkpoints at the end."""

import json
from typing import ClassVar

import pytest
from attrs import define, field

from nuikit.config import Schema

from topikit.pipeline.artifacts import MessagesArtifact
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.runner import Pipeline
from topikit.pipeline.steps.base import AugmentationProcessor
from topikit.pipeline.steps.base_config import (
    AugmentationProcessorConfig,
    artifact_input,
)


class _Inputs(Schema):
    messages: str = artifact_input(MessagesArtifact, primary=True)


class _StepConfig(AugmentationProcessorConfig):
    input_artifacts: _Inputs
    fails: bool = False


@define
class _Recording(AugmentationProcessor[_StepConfig]):
    """Step that appends its name to a shared list when it runs and when it saves."""

    kind: ClassVar[str] = "recording"
    calls: list[str] = field(factory=list)

    def process(self, input_keys, output_key, context):
        if self.config.fails:
            raise RuntimeError("boom")
        self.calls.append(f"run:{self.name}")
        return None, context

    def save(self, context):
        self.calls.append(f"save:{self.name}")


def _step(name, calls, **settings):
    config = _StepConfig.model_validate(
        {
            "kind": "recording",
            "name": name,
            "input_artifacts": {"messages": "etl_output"},
            **settings,
        }
    )
    step = _Recording(config)
    step.calls = calls
    return step


def test_enabled_steps_run_and_save_in_order_and_disabled_ones_are_skipped(context):
    calls = []
    steps = [_step("a", calls), _step("b", calls, enabled=False), _step("c", calls)]
    collector = MetadataCollector()

    context = Pipeline(steps, collector).execute(context)

    saved = json.loads(context.get_checkpoint_path().read_text())
    assert calls == ["run:a", "save:a", "run:c", "save:c"]
    assert (saved["stage"], saved["step_id"], sorted(collector.get_all())) == (
        "c",
        1,
        ["a", "c"],
    )
    assert collector.get_for_processor("a")["execution_time_seconds"] >= 0


def test_failing_step_stops_the_run_with_its_own_error(context):
    calls = []
    steps = [_step("a", calls), _step("b", calls, fails=True), _step("c", calls)]

    with pytest.raises(RuntimeError, match="boom"):
        Pipeline(steps, MetadataCollector()).execute(context)

    assert calls == ["run:a", "save:a"]
