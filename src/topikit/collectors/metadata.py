"""Metadata collector: facts that steps report about a run."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from attrs import define, field


@define
class MetadataCollector:
    """Metadata of one run, by step name."""

    metadata: dict[str, dict[str, Any]] = field(factory=dict)

    def collect(self, processor_name: str, key: str, value: object) -> None:
        self.metadata.setdefault(processor_name, {})[key] = value

    def get_all(self) -> dict[str, dict[str, Any]]:
        return self.metadata

    def get_for_processor(self, processor_name: str) -> dict[str, Any]:
        return self.metadata.get(processor_name, {})

    def write(self, path: Path) -> None:
        """Write the metadata as JSON, keeping the steps a file at `path` has more.

        A run that resumes writes to the file of the run it continues, and reports
        only the steps it ran again. NumPy values become numbers and lists; other
        values `json` cannot encode become strings.
        """
        earlier: dict[str, Any] = {}
        if path.exists():
            try:
                earlier = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                earlier = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(
            {**earlier, **self.metadata}, indent=2, ensure_ascii=False, default=_encode
        )
        path.write_text(text + "\n", encoding="utf-8")


def _encode(value: object) -> object:
    """Return what `json` writes for a value it cannot encode."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)
