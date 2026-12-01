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

from topikit.llm import LLMClient
from topikit.pipeline.artifacts import ArtifactFactory, ArtifactManager
from topikit.pipeline.artifacts.base import ArtifactConfig
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.runner import Pipeline
from topikit.pipeline.steps.base import Processor
from topikit.pipeline.steps.base_config import ProcessorConfig
from topikit.pipeline.steps.factory import ProcessorFactory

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
        min_length=1,
        description="keys of steps, not their names, each once; a step left out "
        "does not run and is not validated",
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
        steps, order = data.get("steps", {}), data.get("execution_order")
        if (
            not isinstance(steps, Mapping)
            or not isinstance(order, Sequence)
            or isinstance(order, str)
        ):
            return data
        unknown = [key for key in order if key not in steps]
        if unknown:
            raise ValueError(
                f"execution_order names {', '.join(map(str, unknown))}, which "
                f"pipeline.steps does not define; its keys are "
                f"{', '.join(map(str, steps)) or 'none'}"
            )
        repeated = sorted({str(key) for key in order if order.count(key) > 1})
        if repeated:
            raise ValueError(
                f"execution_order names {', '.join(repeated)} more than once; "
                "to run a step twice, define it twice under different keys and names"
            )
        for key in order:
            step = steps[key]
            has_kind = isinstance(step, KindConfig) or (
                isinstance(step, Mapping) and step.get("kind")
            )
            if not has_kind:
                raise ValueError(
                    f"pipeline.steps.{key} has no `kind`: only a params file or an "
                    "override defines it, not the recipe; define the step, or take "
                    f"{key} out of execution_order"
                )
        return {**data, "steps": {key: steps[key] for key in order}}

    @model_validator(mode="after")
    def _names_differ(self) -> Self:
        keys_by_name: dict[str, list[str]] = {}
        for key, step in self.steps.items():
            keys_by_name.setdefault(step.name, []).append(key)
        shared = {name: keys for name, keys in keys_by_name.items() if len(keys) > 1}
        if shared:
            name, keys = next(iter(shared.items()))
            raise ValueError(
                f"steps {' and '.join(keys)} share the name {name}: a name is a "
                "step's folder, its artifact and the prefix of its columns; rename "
                "one of them"
            )
        return self

    @property
    def uses_llm(self) -> bool:
        """Whether a step that runs calls the LLM."""
        return any(
            step.enabled and ProcessorFactory.get_class(step.kind).uses_llm
            for step in self.steps.values()
        )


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
        "and overwrite their output unless `enabled: false`; a new runs/<run_name>/ "
        "gets only config.yaml and run.json; null: start fresh",
    )

    @field_validator("preload", mode="before")
    @classmethod
    def _preload_by_kind(cls, data: Any) -> Any:
        """Validate each entry against the config of the kind it is listed under."""
        if not isinstance(data, Mapping):
            return data
        for kind, entries in data.items():
            if isinstance(entries, Mapping | str) or not isinstance(entries, Sequence):
                raise ValueError(
                    f"preload.{kind} must be a list of artifacts, "
                    "each with a name and a path"
                )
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
    # What the run starts from, read once: a checkpoint's context, or the preload.
    _resumed: ProcessingContext | None = field(default=None, init=False)
    _preloaded: ArtifactManager | None = field(default=None, init=False)

    def build(self) -> Pipeline:
        """Build every step of `execution_order`; fails before any step runs.

        It reads the checkpoint or the preloaded files, so that a missing file or
        a step whose input nothing provides is refused here.
        """
        self.processors = []
        for key in self.pipeline.execution_order:
            self.add_processor(ProcessorFactory.from_config(self.pipeline.steps[key]))
        self._check_requirements()
        self._check_inputs(self._starting_artifacts())
        if any(p.uses_llm and p.config.enabled for p in self.processors):
            assert self.llm is not None
            self.llm.check()
        return Pipeline(self.processors, self.metadata_collector)

    def _check_requirements(self) -> None:
        """Refuse steps whose packages are missing, naming every extra at once."""
        missing = [
            (p, p.missing_modules()) for p in self.processors if p.config.enabled
        ]
        missing = [(p, modules) for p, modules in missing if modules]
        if not missing:
            return
        steps = ", ".join(f"{p.name} ({', '.join(m)})" for p, m in missing)
        extras = sorted({p.extra for p, _ in missing if p.extra})
        raise ConfigError(
            f"packages of these steps are not installed: {steps}; run "
            f"`uv sync {' '.join(f'--extra {extra}' for extra in extras)}`, "
            "or `make setup` for every extra"
        )

    def _starting_artifacts(self) -> ArtifactManager:
        if self.context.checkpoint is not None:
            if self._resumed is None:
                self._resumed = ProcessingContext.load_checkpoint(
                    self.context.checkpoint
                )
            return self._resumed.artifact_manager
        if self._preloaded is None:
            self._preloaded = ArtifactManager.restore(self.context.preload)
        return self._preloaded

    def _check_inputs(self, artifacts: ArtifactManager) -> None:
        """Refuse a step whose input no earlier step or starting artifact provides."""
        available = artifacts.keys()
        resumes = self.context.checkpoint is not None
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
                        "earlier step that writes or filters, or a starting artifact"
                    )
            if not processor.registers_artifact:
                continue
            output = processor.config.get_output_key()
            # A run that resumes writes again what its checkpoint already has.
            if output in available and not resumes:
                raise ConfigError(
                    f"step {processor.name} would replace the {output.kind} "
                    f"artifact {output.name} of context.preload; rename the step"
                )
            available.add(output)

    def build_context(self, working_dir: Path) -> ProcessingContext:
        """Return the context to start from: a checkpoint's, or a fresh one.

        Args:
            working_dir: where a fresh run writes; a resumed run keeps the directory
                its checkpoint records.
        """
        artifacts = self._starting_artifacts()
        config = {
            "pipeline": self.pipeline.model_dump(mode="json"),
            "context": self.context.model_dump(mode="json"),
        }
        if self._resumed is not None:
            # The checkpoint describes the run that continues, not the one it was.
            self._resumed.config = config
            return self._resumed
        return ProcessingContext(
            working_dir=working_dir,
            step_id=-1,
            stage="initialized",
            artifact_manager=artifacts,
            config=config,
        )

    def add_processor(self, processor: Processor[Any]) -> Self:
        """Append a step to the chain, wired to the collector and the LLM client."""
        if processor.uses_llm and processor.config.enabled:
            if self.llm is None:
                raise ConfigError(
                    f"step {processor.name} ({processor.kind}) calls an LLM and "
                    "none is configured; set LLM_MODEL_NAME and LLM_API_KEY in .env"
                )
            processor.set_llm(self.llm)
        processor.set_metadata_collector(self.metadata_collector)
        self.processors.append(processor)
        return self
