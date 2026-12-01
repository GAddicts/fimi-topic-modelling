"""Processor factory: the registry of step kinds and the mirrors of their configs."""

from typing import Any

from nuikit.configgen import ConfigFile
from nuikit.registry import ConfigurableFactory

from topikit.pipeline.steps.base import Processor

CONFIG_GROUP = "steps"


class ProcessorFactory(ConfigurableFactory[Processor[Any]]):
    """Registry of step kinds; a step's `kind` under pipeline.steps selects one.

    It sets no `config_group`: nuikit would write every mirror into one folder, and
    `config_files` writes them by category instead.
    """

    @classmethod
    def config_files(cls) -> list[ConfigFile]:
        """Return `steps/<category>/<module>.yaml` for each kind, as its module lies."""
        return [
            ConfigFile(cls.config_path(kind), cls.get_class(kind).Config, kind=kind)
            for kind in cls.list_registered()
        ]

    @classmethod
    def config_path(cls, kind: str) -> str:
        """Return the mirror of `kind`, relative to the configs directory."""
        category, module = cls.get_class(kind).__module__.split(".")[-2:]
        return f"{CONFIG_GROUP}/{category}/{module}.yaml"
