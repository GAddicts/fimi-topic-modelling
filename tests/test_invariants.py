"""Repository-wide invariants: configs, import layers and model pins hold."""

from typing import Any, cast

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from importlinter.cli import lint_imports
from omegaconf import OmegaConf

from nuikit import configgen, registry

from topikit import paths
from topikit.config import GENERATED, MainConfig
from topikit.pipeline.builder import PipelineBuilder
from topikit.pipeline.steps.factory import ProcessorFactory

# Required settings that are not text, by their key in a kind's mirror.
REQUIRED_VALUES = {
    "categories.topics": {},
    "categories.topics_for_cleaning_with_clustering": {},
}
MIRRORS = [f for f in GENERATED if f.path.startswith("defaults/")]


@pytest.mark.parametrize("mirror", MIRRORS, ids=lambda f: f.path)
def test_entry_config_composes_its_mirror_and_validates(mirror):
    entry = mirror.path.removeprefix("defaults/").removesuffix(".yaml")
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name=entry)

    mirror.schema.from_hydra(cfg)
    assert set(OmegaConf.load(paths.CONFIGS_DIR / mirror.path)) <= set(cfg)


def test_generated_configs_are_fresh():
    files = [*GENERATED, *registry.config_files("topikit")]

    assert configgen.stale(files, paths.CONFIGS_DIR) == [], "run `make configs`"


def test_every_kind_builds_from_its_generated_yaml_once_required_fields_are_set():
    for kind in ProcessorFactory.list_registered():
        yaml = OmegaConf.load(paths.CONFIGS_DIR / ProcessorFactory.config_path(kind))
        for key in OmegaConf.missing_keys(yaml):
            OmegaConf.update(yaml, key, REQUIRED_VALUES.get(key, "placeholder"))
        data = OmegaConf.to_container(yaml, resolve=True)
        ProcessorFactory.from_config(cast("dict[str, Any]", data))


@pytest.mark.parametrize("recipe", ["one_stage", "two_stage"])
def test_every_recipe_composes_and_validates(recipe):
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name="run", overrides=[f"pipeline/recipe={recipe}"])

    assert MainConfig.from_hydra(cfg).pipeline.execution_order


def test_inline_pipeline_composes_and_validates_without_a_recipe():
    overrides = [
        "~pipeline/recipe",
        "~pipeline/params",
        "+pipeline/custom=example-inline",
    ]
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name="run", overrides=overrides)

    assert len(MainConfig.from_hydra(cfg).pipeline.execution_order) == 11


def test_import_layers_hold():
    assert lint_imports() == 0


SHIPPED = {
    "one_stage": ["pipeline/recipe=one_stage"],
    "two_stage": ["pipeline/recipe=two_stage"],
    "inline": [
        "~pipeline/recipe",
        "~pipeline/params",
        "+pipeline/custom=example-inline",
    ],
}


def _shipped(name: str, *overrides: str) -> MainConfig:
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        cfg = compose(config_name="run", overrides=[*SHIPPED[name], *overrides])
    return cast("MainConfig", MainConfig.from_hydra(cfg))


@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_pipeline_builds_with_each_input_provided(
    name, tmp_path, fake_llm
):
    messages = tmp_path / "messages.parquet"
    pd.DataFrame({"text": ["a"]}).to_parquet(messages, index=False)
    cfg = _shipped(
        name, f"context.preload.messages=[{{name: etl_output, path: {messages}}}]"
    )

    built = PipelineBuilder(cfg.pipeline, cfg.context, llm=fake_llm([])).build()

    assert len(built.processors) == len(cfg.pipeline.execution_order)


@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_model_is_pinned_to_a_commit(name):
    steps: Any = _shipped(name).pipeline.steps.values()

    revisions = [s.model_revision for s in steps if hasattr(s, "model_revision")]

    assert revisions and all(len(revision) == 40 for revision in revisions)


def test_every_step_a_params_file_tunes_is_a_step_of_a_recipe():
    recipes = [_shipped(name).pipeline.steps for name in ("one_stage", "two_stage")]
    known = {key for steps in recipes for key in steps}

    for path in (paths.CONFIGS_DIR / "pipeline" / "params").glob("*.yaml"):
        tuned = set(cast("Any", OmegaConf.load(path))["steps"])
        assert tuned <= known, path.name


def test_params_file_changes_the_values_of_the_recipe_it_is_laid_over():
    daily = _shipped("two_stage", "pipeline/params=daily").pipeline.steps["hdbscan"]
    weekly = _shipped("two_stage", "pipeline/params=weekly").pipeline.steps["hdbscan"]

    assert (
        cast("Any", daily).min_cluster_size,
        cast("Any", weekly).min_cluster_size,
    ) == (12, 20)
