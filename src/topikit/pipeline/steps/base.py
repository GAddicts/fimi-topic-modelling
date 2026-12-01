"""Processor bases: a step of the pipeline, and its three ways to produce output."""

import importlib.util
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import structlog
from attrs import define, field, frozen

from nuikit.errors import DataError
from nuikit.registry import Configurable

from topikit.llm import LLMClient
from topikit.pipeline.artifacts import ArtifactFactory, ArtifactKey
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.steps.base_config import (
    AugmentationProcessorConfig,
    ProcessorConfig,
    TransformationProcessorConfig,
)

log = structlog.stdlib.get_logger()


@frozen
class ProcessorOutput:
    """What `process` hands back for `execute` to store."""

    data: Any
    # One mapping per row of the primary input, each with an `id`; None: no link.
    link_metadata: list[dict[str, Any]] | None = None


@define
class Processor[C: ProcessorConfig](Configurable[C], ABC):
    """One step of the pipeline: reads artifacts by key, writes its output."""

    # Extra of pyproject.toml that provides `requires`; None: the base install does.
    extra: ClassVar[str | None] = None
    # Modules the step imports when it runs.
    requires: ClassVar[tuple[str, ...]] = ()
    uses_llm: ClassVar[bool] = False
    # False: the step only adds columns, so no artifact carries its name.
    registers_artifact: ClassVar[bool] = True

    metadata_collector: MetadataCollector | None = field(default=None, init=False)
    llm: LLMClient | None = field(default=None, init=False)

    def missing_modules(self) -> list[str]:
        """Return the modules of `requires` that are not installed."""
        return [m for m in self.requires if importlib.util.find_spec(m) is None]

    @property
    def name(self) -> str:
        return self.config.name

    @abstractmethod
    def execute(self, context: ProcessingContext) -> ProcessingContext: ...

    @abstractmethod
    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]: ...

    def save(self, context: ProcessingContext) -> None:
        """Store what the step fitted, after it ran; nothing by default."""

    def load(self, context: ProcessingContext) -> None:
        """Restore what `save` stored; nothing by default."""

    def should_execute(self, context: ProcessingContext) -> bool:
        return self.config.enabled

    def set_metadata_collector(self, collector: MetadataCollector) -> None:
        self.metadata_collector = collector

    def set_llm(self, llm: LLMClient) -> None:
        self.llm = llm

    def collect_metadata(self, key: str, value: object) -> None:
        if self.metadata_collector:
            self.metadata_collector.collect(self.name, key, value)


@define
class AugmentationProcessor[C: AugmentationProcessorConfig](Processor[C], ABC):
    """Step that changes its primary input in place and makes no new artifact."""

    registers_artifact: ClassVar[bool] = False

    def execute(self, context: ProcessingContext) -> ProcessingContext:
        input_keys = self.config.get_input_keys()
        _, context = self.process(input_keys, None, context)
        return context


@define
class FilteringProcessor[C: AugmentationProcessorConfig](Processor[C], ABC):
    """Step that registers a subset of its primary input, a table, under its name.

    `process` returns `ProcessorOutput(data=<row indices to keep>)`. The subset
    shares the input's file and is not linked to it. A subset without rows is
    refused.
    """

    def execute(self, context: ProcessingContext) -> ProcessingContext:
        input_keys = self.config.get_input_keys()
        output_key = self.config.get_output_key()

        output, context = self.process(input_keys, None, context)
        if output is None:
            raise TypeError(f"{type(self).__name__}.process must return the indices")
        if len(output.data) == 0:
            raise DataError(
                f"step {self.name} keeps no messages, so the steps after it have "
                "nothing to work on; loosen its query, or look at the step before it"
            )

        primary_key = input_keys[self.config.get_primary_input()]
        primary, _ = context.artifact_manager.get_artifact(primary_key)
        subset = ArtifactFactory.clone(
            primary, name=output_key.name, indices=output.data
        )
        context.artifact_manager.register(subset)
        log.debug("output_registered", kind=output_key.kind, name=output_key.name)
        return context


@define
class TransformationProcessor[C: TransformationProcessorConfig](Processor[C], ABC):
    """Step that writes a new artifact and links its primary input to it."""

    def execute(self, context: ProcessingContext) -> ProcessingContext:
        input_keys = self.config.get_input_keys()
        output_key = self.config.get_output_key()

        output, context = self.process(input_keys, output_key, context)
        if output is None:
            raise TypeError(f"{type(self).__name__}.process must return its output")

        artifact = ArtifactFactory.build_and_save(
            output_key.kind,
            path=context.working_dir / self.name,
            name=output_key.name,
            data=output.data,
        )
        primary_key = input_keys[self.config.get_primary_input()]
        context.artifact_manager.register(
            artifact, parent_key=primary_key, link_metadata=output.link_metadata
        )
        log.debug(
            "output_registered",
            kind=output_key.kind,
            name=output_key.name,
            parent=primary_key.name,
        )
        return context
