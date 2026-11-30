"""`topikit-run` records its config and runs the configured steps in the run folder."""

import json

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

from topikit import paths
from topikit.cli import run


def _compose(tmp_path, *overrides):
    messages = tmp_path / "messages.parquet"
    pd.DataFrame(
        {
            "text": ["a", "b", "c"],
            "hdbscan:clusters": [{"id": 0}, {"id": -1}, {"id": 0}],
        }
    ).to_parquet(messages, index=False)
    with initialize_config_dir(str(paths.CONFIGS_DIR)):
        return compose(
            config_name="run",
            overrides=[
                "run_name=t",
                f"context.preload.messages=[{{name: etl_output, path: {messages}}}]",
                *overrides,
            ],
        )


def _keep(name: str, query: str = "id != -1") -> str:
    return (
        f"+pipeline.steps.{name}={{kind: messages_by_link_filtering, name: {name}, "
        f"link_name: 'hdbscan:clusters', query: '{query}', "
        "input_artifacts: {messages: etl_output}}"
    )


def test_run_writes_its_config_step_output_checkpoint_and_metadata(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.delenv("LLM_MODEL_NAME", raising=False)
    cfg = _compose(tmp_path, "pipeline.execution_order=[kept]", _keep("kept"))

    run.main(cfg)

    run_dir = tmp_path / "runs" / "t"
    checkpoint = json.loads((run_dir / "pipeline_checkpoint.json").read_text())
    metadata = json.loads((run_dir / "metadata" / "ml.json").read_text())
    kept = [
        a for a in checkpoint["artifact_manager"]["messages"] if a["name"] == "kept"
    ]
    assert (run_dir / "config.yaml").is_file()
    assert (kept[0]["indices"], metadata["kept"]["out_messages"]) == ([0, 2], 2)


def test_step_that_cannot_be_built_leaves_no_run_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.delenv("LLM_MODEL_NAME", raising=False)
    cfg = _compose(
        tmp_path,
        "pipeline/recipe=two_stage",
    )

    with pytest.raises(SystemExit) as exit_info:
        run.main(cfg)

    assert (exit_info.value.code, (tmp_path / "runs").exists()) == (2, False)


def test_missing_input_file_leaves_no_run_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    cfg = _compose(tmp_path, "pipeline.execution_order=[kept]", _keep("kept"))
    (tmp_path / "messages.parquet").unlink()

    with pytest.raises(SystemExit) as exit_info:
        run.main(cfg)

    assert (exit_info.value.code, (tmp_path / "runs").exists()) == (3, False)


def test_pipeline_without_an_llm_step_runs_when_the_llm_has_no_key(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setenv("LLM_MODEL_NAME", "some-model")
    monkeypatch.setenv("LLM_API_KEY", "")
    cfg = _compose(tmp_path, "pipeline.execution_order=[kept]", _keep("kept"))

    run.main(cfg)

    assert (tmp_path / "runs" / "t" / "pipeline_checkpoint.json").is_file()


def test_run_that_fails_at_a_step_still_writes_what_earlier_steps_reported(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    cfg = _compose(
        tmp_path,
        "pipeline.execution_order=[kept,none]",
        _keep("kept"),
        _keep("none", "id == 99"),
    )

    with pytest.raises(SystemExit) as exit_info:
        run.main(cfg)

    metadata = json.loads(
        (tmp_path / "runs" / "t" / "metadata" / "ml.json").read_text()
    )
    assert (exit_info.value.code, metadata["kept"]["out_messages"]) == (3, 2)


def test_resumed_run_continues_in_the_first_runs_directory_and_keeps_its_metadata(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    first = tmp_path / "runs" / "t"
    run.main(_compose(tmp_path, "pipeline.execution_order=[kept]", _keep("kept")))
    cfg = _compose(
        tmp_path,
        "run_name=second",
        f"context.checkpoint={first / 'pipeline_checkpoint.json'}",
        "pipeline.execution_order=[noise]",
        _keep("noise", "id == -1"),
    )

    run.main(cfg)

    metadata = json.loads((first / "metadata" / "ml.json").read_text())
    checkpoint = json.loads((first / "pipeline_checkpoint.json").read_text())
    assert (
        metadata["kept"]["out_messages"],
        metadata["noise"]["out_messages"],
        checkpoint["config"]["pipeline"]["execution_order"],
        sorted(p.name for p in (tmp_path / "runs" / "second").iterdir()),
    ) == (2, 1, ["noise"], ["config.yaml", "run.json"])
