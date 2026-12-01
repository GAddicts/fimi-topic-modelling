"""Schemas of the entry configs; `make configs` mirrors them to configs/defaults/."""

from typing import Literal

from pydantic import Field, NonNegativeInt

from nuikit.config import Schema
from nuikit.configgen import ConfigFile
from nuikit.logging import LogFormat, LogLevel

from topikit.llm import LLMConfig
from topikit.pipeline.builder import ContextConfig, PipelineConfig
from topikit.pipeline.steps.factory import ProcessorFactory
from topikit.pipeline.steps.representation.classification import CategoriesConfig


class TaxonomyConfig(Schema):
    """What a project looks for in its messages; recipes pass it to their steps."""

    categories: CategoriesConfig
    seed_words: list[str] | None = Field(
        default=None, description="lowercase words c-TF-IDF boosts; null: none"
    )


class MainConfig(Schema):
    """Entry config of `topikit-run` (configs/run.yaml)."""

    run_name: str = Field(
        default="${now:%Y-%m-%d_%H-%M-%S}", description="directory under runs/"
    )
    seed: NonNegativeInt = 42
    deterministic: bool = Field(
        default=False, description="true: deterministic torch kernels, slower"
    )
    log_level: LogLevel = Field(default="info", description="debug|info|warning|error")
    log_format: LogFormat = Field(
        default="auto",
        description="auto|console|json; auto: console in a terminal, JSON otherwise",
    )
    device: Literal["cpu", "cuda", "mps"] = Field(
        default="cpu",
        description="cpu|cuda|mps; recipes pass it to the embedding step",
    )
    context: ContextConfig = ContextConfig()
    llm: LLMConfig = LLMConfig()
    pipeline: PipelineConfig
    taxonomy: TaxonomyConfig


GENERATED = (
    ConfigFile("defaults/run.yaml", MainConfig, groups=("pipeline", "taxonomy")),
    *ProcessorFactory.config_files(),
)
