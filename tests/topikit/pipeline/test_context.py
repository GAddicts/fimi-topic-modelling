"""A processing context checkpoints before each step and is rebuilt from the file."""

import json

import pytest

from nuikit.errors import DataError

from topikit.pipeline.context import ProcessingContext


def test_starting_a_step_checkpoints_the_state_before_it(context):
    context.start_step("minilm")

    saved = json.loads(context.get_checkpoint_path().read_text())
    assert (saved["step_id"], saved["stage"], context.step_id, context.stage) == (
        -1,
        "initialized",
        0,
        "minilm",
    )


def test_loaded_checkpoint_restores_the_context_and_its_artifacts(embedded):
    embedded.config = {"pipeline": {"execution_order": []}}
    embedded.save_checkpoint()

    loaded = ProcessingContext.load_checkpoint(embedded.get_checkpoint_path())

    assert (
        loaded.working_dir,
        loaded.step_id,
        loaded.config,
        loaded.artifact_manager.serialize(),
    ) == (
        embedded.working_dir,
        embedded.step_id,
        embedded.config,
        embedded.artifact_manager.serialize(),
    )


def test_context_knows_whether_its_checkpoint_exists(context):
    before = context.has_checkpoint()

    context.save_checkpoint()

    assert (before, context.has_checkpoint()) == (False, True)


def test_missing_checkpoint_is_a_data_error_naming_the_setting(tmp_path):
    with pytest.raises(DataError, match=r"context\.checkpoint"):
        ProcessingContext.load_checkpoint(tmp_path / "pipeline_checkpoint.json")


def test_file_that_is_not_a_checkpoint_is_a_data_error(tmp_path):
    path = tmp_path / "pipeline_checkpoint.json"
    path.write_text('{"stage": "x"}')

    with pytest.raises(DataError, match="not a pipeline checkpoint"):
        ProcessingContext.load_checkpoint(path)


def test_checkpoint_with_an_artifact_that_cannot_be_restored_is_a_data_error(embedded):
    embedded.save_checkpoint()
    path = embedded.get_checkpoint_path()
    content = json.loads(path.read_text())
    del content["artifact_manager"]["embeddings"][0]["path"]
    path.write_text(json.dumps(content))

    with pytest.raises(DataError, match="cannot be restored"):
        ProcessingContext.load_checkpoint(path)


def test_saving_a_checkpoint_leaves_no_partial_file_behind(context):
    context.save_checkpoint()

    assert [p.name for p in context.working_dir.iterdir()] == [
        "pipeline_checkpoint.json"
    ]
