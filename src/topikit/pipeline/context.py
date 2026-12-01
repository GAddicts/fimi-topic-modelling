"""Processing context: the state a run carries from step to step, and its checkpoint."""

import json
from pathlib import Path
from typing import Any

from attrs import define, field
from pydantic import BaseModel, ValidationError

from nuikit.errors import ConfigError, DataError

from topikit.pipeline.artifacts import ArtifactManager

CHECKPOINT_NAME = "pipeline_checkpoint.json"


class _Checkpoint(BaseModel):
    """Content of a checkpoint file."""

    working_dir: Path
    step_id: int = 0
    stage: str
    artifact_manager: dict[str, list[dict[str, Any]]]
    config: dict[str, Any] = {}


@define
class ProcessingContext:
    """State of a run: where it writes, the step it is at and its artifacts."""

    working_dir: Path
    step_id: int
    stage: str
    artifact_manager: ArtifactManager
    # The resolved pipeline config as JSON data, copied into every checkpoint.
    config: dict[str, Any] = field(factory=dict)

    def start_step(self, stage: str) -> None:
        self.save_checkpoint()
        self.step_id += 1
        self.stage = stage

    def save_checkpoint(self, *, checkpoint_path: Path | None = None) -> None:
        """Write the checkpoint; None: to the default path in the working directory."""
        checkpoint = _Checkpoint(
            working_dir=self.working_dir,
            step_id=self.step_id,
            stage=self.stage,
            artifact_manager=self.artifact_manager.serialize(),
            config=self.config,
        )
        path = checkpoint_path or self.get_checkpoint_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            checkpoint.model_dump(mode="json"), indent=2, ensure_ascii=False
        )
        part = path.with_name(path.name + ".part")
        part.write_text(text + "\n", encoding="utf-8")
        part.replace(path)

    @classmethod
    def load_checkpoint(cls, checkpoint_path: Path) -> ProcessingContext:
        """Rebuild the context a checkpoint describes; its artifact files must exist."""
        try:
            text = checkpoint_path.read_text(encoding="utf-8")
            checkpoint = _Checkpoint.model_validate_json(text)
        except FileNotFoundError as e:
            raise DataError(
                f"no checkpoint at {checkpoint_path}; fix context.checkpoint"
            ) from e
        except ValidationError as e:
            raise DataError(
                f"{checkpoint_path} is not a pipeline checkpoint: "
                f"{e.error_count()} invalid fields; point context.checkpoint at a "
                f"{CHECKPOINT_NAME} that a run wrote"
            ) from e
        try:
            manager = ArtifactManager.restore(checkpoint.artifact_manager)
        except (ConfigError, ValidationError) as e:
            raise DataError(
                f"{checkpoint_path} lists an artifact that cannot be restored: "
                f"{str(e).partition(chr(10))[0]}; point context.checkpoint at a "
                f"{CHECKPOINT_NAME} that a run wrote"
            ) from e
        return cls(
            working_dir=checkpoint.working_dir,
            step_id=checkpoint.step_id,
            stage=checkpoint.stage,
            artifact_manager=manager,
            config=checkpoint.config,
        )

    def get_checkpoint_path(self) -> Path:
        return self.working_dir / CHECKPOINT_NAME

    def has_checkpoint(self) -> bool:
        return self.get_checkpoint_path().exists()
