"""Processor config bases: which artifacts a step reads and what it produces."""

from abc import ABC
from typing import Any, ClassVar, cast

from attrs import frozen
from pydantic import Field

from nuikit.config import Schema
from nuikit.registry import KindConfig

from topikit.pipeline.artifacts.base import Artifact, ArtifactKey


def artifact_input(artifact: type[Artifact[Any]], *, primary: bool = False) -> Any:
    """Declare a field of `InputArtifacts`: the name of an artifact of one kind.

    Args:
        artifact: registered artifact class the step reads.
        primary: the input the step's output belongs to: it is linked to it, added
            to it, or a subset of it. Exactly one input is primary.
    """
    return Field(json_schema_extra={"artifact_kind": artifact.kind, "primary": primary})


@frozen
class _InputSpec:
    """What `artifact_input` declares of one input."""

    kind: str
    primary: bool


class ProcessorConfig(KindConfig, ABC):
    """Settings every step has.

    Each concrete subclass declares `input_artifacts: InputArtifacts`, a schema whose
    fields are made with `artifact_input`.
    """

    name: str = Field(
        pattern=r"^[A-Za-z0-9_-]+$",
        description="letters, digits, _ and -; names the step's output artifact, "
        "the columns it adds and, for a step that writes files, its folder in the "
        "run directory",
    )
    enabled: bool = True

    @classmethod
    def _inputs(cls) -> dict[str, _InputSpec]:
        """Return what `artifact_input` recorded, by field of `input_artifacts`."""
        declared = cls.model_fields.get("input_artifacts")
        schema = declared.annotation if declared else None
        if not (isinstance(schema, type) and issubclass(schema, Schema)):
            raise TypeError(
                f"{cls.__name__} must declare `input_artifacts: InputArtifacts`, "
                "typed as a Schema"
            )
        inputs: dict[str, _InputSpec] = {}
        for name, field in schema.model_fields.items():
            extra = field.json_schema_extra
            if not isinstance(extra, dict) or "artifact_kind" not in extra:
                raise TypeError(
                    f"{schema.__qualname__}.{name} must be declared "
                    "with artifact_input(<ArtifactClass>)"
                )
            inputs[name] = _InputSpec(
                kind=str(extra["artifact_kind"]), primary=bool(extra["primary"])
            )
        return inputs

    def get_input_keys(self) -> dict[str, ArtifactKey]:
        # Declared by each subclass with its own type, so the base cannot name it.
        names = cast("Any", self).input_artifacts
        return {
            name: ArtifactKey(spec.kind, getattr(names, name))
            for name, spec in self._inputs().items()
        }

    @classmethod
    def get_primary_input(cls) -> str:
        primary = [name for name, spec in cls._inputs().items() if spec.primary]
        if len(primary) != 1:
            raise TypeError(
                f"{cls.__name__}.InputArtifacts must mark exactly one field "
                f"with artifact_input(..., primary=True), found {len(primary)}"
            )
        return primary[0]

    @classmethod
    def validate_config_structure(cls) -> None:
        cls.get_primary_input()

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        if ABC not in cls.__bases__:
            cls.validate_config_structure()


class AugmentationProcessorConfig(ProcessorConfig, ABC):
    """Settings of a step whose output is its primary input, changed or cut down."""

    def get_output_key(self) -> ArtifactKey:
        primary = self.get_input_keys()[self.get_primary_input()]
        return ArtifactKey(primary.kind, self.name)


class TransformationProcessorConfig(ProcessorConfig, ABC):
    """Settings of a step that writes a new artifact, of `output_artifact_type`."""

    output_artifact_type: ClassVar[type[Artifact[Any]]]

    def get_output_key(self) -> ArtifactKey:
        return ArtifactKey(self.output_artifact_type.kind, self.name)

    @classmethod
    def validate_config_structure(cls) -> None:
        super().validate_config_structure()
        if not hasattr(cls, "output_artifact_type"):
            raise TypeError(
                f"{cls.__name__} must define `output_artifact_type`, "
                "such as `output_artifact_type = EmbeddingsArtifact`"
            )
