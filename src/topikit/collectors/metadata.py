"""Metadata collector: facts that steps report about a run."""

import json
from pathlib import Path
from typing import Any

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
        """Write the metadata as JSON; values `json` cannot encode become strings."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.metadata, indent=2, ensure_ascii=False, default=str)
        path.write_text(text + "\n", encoding="utf-8")
