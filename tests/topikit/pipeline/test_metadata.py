"""The metadata collector keeps values by step and writes them as JSON."""

import json
from pathlib import Path

import numpy as np

from topikit.pipeline.metadata import MetadataCollector


def test_values_are_kept_by_step_and_a_later_value_replaces_an_earlier_one():
    collector = MetadataCollector()

    collector.collect("umap", "backend", "cpu")
    collector.collect("umap", "backend", "cuml")
    collector.collect("hdbscan", "n_clusters", 3)

    assert (
        collector.get_for_processor("umap"),
        collector.get_for_processor("mmr"),
    ) == (
        {"backend": "cuml"},
        {},
    )
    assert collector.get_all() == {
        "umap": {"backend": "cuml"},
        "hdbscan": {"n_clusters": 3},
    }


def test_written_file_turns_values_json_cannot_encode_into_strings(tmp_path):
    collector = MetadataCollector()
    collector.collect("umap", "model_path", Path("runs/x/model.joblib"))

    collector.write(tmp_path / "metadata" / "ml.json")

    written = json.loads((tmp_path / "metadata" / "ml.json").read_text())
    assert written == {"umap": {"model_path": "runs/x/model.joblib"}}


def test_numpy_values_are_written_as_numbers_and_lists(tmp_path):
    collector = MetadataCollector()
    collector.collect("s", "share", np.float32(0.5))
    collector.collect("s", "shape", np.array([2, 3]))

    collector.write(tmp_path / "ml.json")

    assert json.loads((tmp_path / "ml.json").read_text()) == {
        "s": {"share": 0.5, "shape": [2, 3]}
    }


def test_writing_keeps_the_steps_that_only_the_existing_file_has(tmp_path):
    path = tmp_path / "ml.json"
    first = MetadataCollector()
    first.collect("a", "n", 1)
    first.collect("b", "n", 1)
    first.write(path)
    resumed = MetadataCollector()
    resumed.collect("b", "n", 2)

    resumed.write(path)

    assert json.loads(path.read_text()) == {"a": {"n": 1}, "b": {"n": 2}}
