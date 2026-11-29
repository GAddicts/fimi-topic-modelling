"""`topikit-configs` rewrites stale mirrors and, with --check, only reports them."""

from click.testing import CliRunner

from topikit import paths
from topikit.cli import configs


def test_check_passes_on_the_committed_configs():
    result = CliRunner().invoke(configs.main, ["--check"])

    assert (result.exit_code, result.output) == (0, "")


def test_check_names_the_stale_files_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CONFIGS_DIR", tmp_path)
    monkeypatch.setattr(paths, "ROOT", tmp_path)

    result = CliRunner().invoke(configs.main, ["--check"])

    assert (result.exit_code, "defaults/run.yaml" in result.output) == (2, True)
    assert list(tmp_path.iterdir()) == []


def test_without_check_every_mirror_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CONFIGS_DIR", tmp_path)
    monkeypatch.setattr(paths, "ROOT", tmp_path)

    result = CliRunner().invoke(configs.main, [])

    assert (result.exit_code, (tmp_path / "defaults" / "run.yaml").is_file()) == (
        0,
        True,
    )
    assert (tmp_path / "steps" / "dimred" / "umap.yaml").is_file()
