"""Repository-wide invariants: configs, import layers and model pins hold."""

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_dir
from importlinter.cli import lint_imports
from omegaconf import OmegaConf

from nuikit import configgen, registry

from topikit import paths
from topikit.config import GENERATED, MainConfig
from topikit.processors.factory import ProcessorFactory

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


def test_every_hugging_face_model_default_is_pinned_to_a_commit():
    for kind in ProcessorFactory.list_registered():
        yaml = OmegaConf.load(paths.CONFIGS_DIR / ProcessorFactory.config_path(kind))
        if OmegaConf.select(yaml, "model_name") is not None:
            revision = OmegaConf.select(yaml, "model_revision")
            assert revision is not None and len(revision) == 40, kind
