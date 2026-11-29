"""The metadata collector keeps values by step and writes them as JSON."""

import json
from pathlib import Path

from topikit.collectors import MetadataCollector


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
