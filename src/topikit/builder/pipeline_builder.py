"""Pipeline builder: turns the validated config into steps and a starting context."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Self

from attrs import define, field
from pydantic import (
    BeforeValidator,
    Field,
    SerializeAsAny,
    field_validator,
    model_validator,
)

from nuikit.config import Schema
from nuikit.errors import ConfigError
from nuikit.registry import KindConfig

from topikit.artifacts import ArtifactFactory, ArtifactKey, ArtifactManager
from topikit.artifacts.base import ArtifactConfig
from topikit.collectors import MetadataCollector
from topikit.context import ProcessingContext
from topikit.llm import LLMClient
from topikit.pipeline import Pipeline
from topikit.processors.base import Processor
from topikit.processors.base_config import ProcessorConfig
from topikit.processors.factory import ProcessorFactory

type _Step = Annotated[
    SerializeAsAny[ProcessorConfig], BeforeValidator(ProcessorFactory.validate)
]


class PipelineConfig(Schema):
    """Steps of a run and the order they run in."""

    steps: dict[str, _Step] = Field(
        default={},
        description="step configs by a key of your choice; `kind` picks the step",
    )
    execution_order: list[str] = Field(
        default=[],
        description="keys of steps, not their names; a step left out does not run "
        "and is not validated",
    )

    @model_validator(mode="before")
    @classmethod
    def _steps_that_run(cls, data: Any) -> Any:
        """Drop the steps `execution_order` leaves out, before they are validated.

        A params overlay shared by recipes may tune a step that this recipe lacks,
        and that leaves a step without a kind.
        """
        if not isinstance(data, Mapping):
            return data
        steps, order = data.get("steps"), data.get("execution_order")
        if not isinstance(steps, Mapping) or not isinstance(order, Sequence):
            return data
        kept = {key: step for key, step in steps.items() if key in order}
        return {**data, "steps": kept}

    @model_validator(mode="after")
    def _order_names_steps(self) -> Self:
        unknown = [key for key in self.execution_order if key not in self.steps]
        if unknown:
            raise ValueError(
                f"execution_order names {', '.join(unknown)}, which pipeline.steps "
                f"does not define; its keys are {', '.join(self.steps) or 'none'}"
            )
        return self


class ContextConfig(Schema):
    """Where a run's artifacts come from before its first step."""

    preload: dict[str, list[SerializeAsAny[ArtifactConfig]]] = Field(
        default={},
        description="artifacts that exist before the run, by kind; "
        "each has a name, a path and its kind's fields; "
        "steps rewrite a preloaded table's file to add columns",
    )
    checkpoint: Path | None = Field(
        default=None,
        description="pipeline_checkpoint.json whose artifacts and run directory "
        "the steps continue from, instead of preload; steps it already ran run again "
        "unless `enabled: false`; a new runs/<run_name>/ still gets config.yaml and "
        "run.json; null: start fresh",
    )

    @field_validator("preload", mode="before")
    @classmethod
    def _preload_by_kind(cls, data: Any) -> Any:
        """Validate each entry against the config of the kind it is listed under."""
        if not isinstance(data, Mapping):
            return data
        return {
            kind: [
                ArtifactFactory.validate(
                    entry if isinstance(entry, KindConfig) else {**entry, "kind": kind}
                )
                for entry in entries
            ]
            for kind, entries in data.items()
        }


@define
class PipelineBuilder:
    """Builder of one run's pipeline and context."""

    pipeline: PipelineConfig
    context: ContextConfig
    # None: no LLM is configured, and a step that calls one is refused.
    llm: LLMClient | None = None
    processors: list[Processor[Any]] = field(factory=list, init=False)
    metadata_collector: MetadataCollector = field(factory=MetadataCollector, init=False)

    def build(self) -> Pipeline:
        """Build every step of `execution_order`; fails before any step runs."""
        for key in self.pipeline.execution_order:
            self.add_processor(ProcessorFactory.from_config(self.pipeline.steps[key]))
        self._check_inputs()
        if any(p.uses_llm and p.config.enabled for p in self.processors):
            assert self.llm is not None
            self.llm.check()
        return Pipeline(self.processors, self.metadata_collector)

    def _check_inputs(self) -> None:
        """Refuse a step whose input no earlier step or preloaded artifact provides.

        A checkpoint's artifacts are not known before it is loaded, so a run that
        resumes is not checked.
        """
        if self.context.checkpoint is not None:
            return
        available = {
            ArtifactKey(kind, entry.name)
            for kind, entries in self.context.preload.items()
            for entry in entries
        }
        for processor in self.processors:
            if not processor.config.enabled:
                continue
            for name, key in processor.config.get_input_keys().items():
                if key not in available:
                    names = sorted(k.name for k in available if k.kind == key.kind)
                    raise ConfigError(
                        f"step {processor.name}: input_artifacts.{name} names the "
                        f"{key.kind} artifact {key.name}, which nothing before it "
                        f"provides; available: {', '.join(names) or 'none'}; name an "
                        "earlier step or an artifact of context.preload"
                    )
            available.add(processor.config.get_output_key())

    def build_context(self, working_dir: Path) -> ProcessingContext:
        """Return the context to start from: a checkpoint's, or a fresh one.

        Args:
            working_dir: where a fresh run writes; a resumed run keeps the directory
                its checkpoint records.
        """
        if self.context.checkpoint is not None:
            return ProcessingContext.load_checkpoint(self.context.checkpoint)
        return ProcessingContext(
            working_dir=working_dir,
            step_id=-1,
            stage="initialized",
            artifact_manager=ArtifactManager.restore(self.context.preload),
            config={
                "pipeline": self.pipeline.model_dump(mode="json"),
                "context": self.context.model_dump(mode="json"),
            },
        )

    def add_processor(self, processor: Processor[Any]) -> Self:
        """Append a step to the chain, wired to the collector and the LLM client."""
        if processor.uses_llm and processor.config.enabled:
            if self.llm is None:
                raise ConfigError(
                    f"step {processor.name} ({processor.kind}) calls an LLM and "
                    "none is configured; set llm.model, and LLM_API_KEY in .env"
                )
            processor.set_llm(self.llm)
        processor.set_metadata_collector(self.metadata_collector)
        self.processors.append(processor)
        return self
