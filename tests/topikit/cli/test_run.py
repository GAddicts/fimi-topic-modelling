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


def test_run_writes_its_config_step_output_checkpoint_and_metadata(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.delenv("LLM_MODEL_NAME", raising=False)
    cfg = _compose(
        tmp_path,
        "pipeline.execution_order=[keep]",
        "+pipeline.steps.keep={kind: messages_by_link_filtering, name: kept, "
        "link_name: 'hdbscan:clusters', query: 'id != -1', "
        "input_artifacts: {messages: etl_output}}",
    )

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
