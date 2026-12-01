"""The builder turns configs into steps in execution order and a starting context."""

import importlib.util

import pandas as pd
import pytest
from pydantic import ValidationError

from nuikit.errors import ConfigError, DataError

from topikit.pipeline.artifacts import ArtifactKey
from topikit.pipeline.builder import ContextConfig, PipelineBuilder, PipelineConfig

FILTER = {
    "kind": "messages_by_link_filtering",
    "link_name": "hdbscan:clusters",
    "query": "id != -1",
    "input_artifacts": {"messages": "etl_output"},
}
CLASSIFY = {
    "kind": "cluster_classification",
    "name": "topics",
    "system_prompt": "s",
    "user_prompt": "u",
    "keywords": "ctfidf",
    "documents": "mmr",
    "categories": {"topics": {}, "topics_for_cleaning_with_clustering": {}},
    "input_artifacts": {"clusters": "hdbscan"},
}


MMR = {
    "kind": "mmr_message_selection",
    "name": "mmr",
    "input_artifacts": {
        "clusters": "hdbscan",
        "messages": "etl_output",
        "embeddings": "minilm",
    },
}


@pytest.fixture
def preloaded(tmp_path) -> ContextConfig:
    """Return a context config that preloads a messages and a clusters table."""
    messages, clusters = tmp_path / "messages.parquet", tmp_path / "clusters.parquet"
    pd.DataFrame({"text": ["a", "b"]}).to_parquet(messages, index=False)
    pd.DataFrame({"cluster_id": [0]}).to_parquet(clusters, index=False)
    return ContextConfig.model_validate(
        {
            "preload": {
                "messages": [{"name": "etl_output", "path": messages}],
                "clusters": [{"name": "hdbscan", "path": clusters}],
            }
        }
    )


def _pipeline(steps, execution_order) -> PipelineConfig:
    return PipelineConfig.model_validate(
        {"steps": steps, "execution_order": execution_order}
    )


def test_steps_are_built_in_execution_order_with_their_own_config_class(preloaded):
    pipeline = _pipeline(
        {"first": {**FILTER, "name": "a"}, "second": {**FILTER, "name": "b"}},
        ["second", "first"],
    )
    builder = PipelineBuilder(pipeline, preloaded)

    built = builder.build()

    assert [step.name for step in built.processors] == ["b", "a"]
    assert (
        type(pipeline.steps["first"]).__name__,
        built.processors[0].metadata_collector is builder.metadata_collector,
    ) == ("MessagesByLinkFilteringConfig", True)


def test_building_twice_gives_each_step_once(preloaded):
    builder = PipelineBuilder(
        _pipeline({"a": {**FILTER, "name": "a"}}, ["a"]), preloaded
    )

    builder.build()

    assert len(builder.build().processors) == 1


def test_execution_order_naming_an_undefined_step_lists_every_defined_key():
    steps = {"a": {**FILTER, "name": "a"}, "umap": {**FILTER, "name": "b"}}

    with pytest.raises(ValidationError, match=r"names umpa.*its keys are a, umap"):
        _pipeline(steps, ["a", "umpa"])


@pytest.mark.parametrize("order", [[], None], ids=["empty", "missing"])
def test_pipeline_that_runs_no_step_is_refused(order):
    data = {"steps": {"a": {**FILTER, "name": "a"}}}
    if order is not None:
        data["execution_order"] = order

    with pytest.raises(ValidationError, match="execution_order"):
        PipelineConfig.model_validate(data)


def test_step_named_twice_in_execution_order_is_refused():
    with pytest.raises(ValidationError, match="names a more than once"):
        _pipeline({"a": {**FILTER, "name": "a"}}, ["a", "a"])


def test_two_steps_sharing_a_name_are_refused():
    steps = {"first": {**FILTER, "name": "same"}, "second": {**FILTER, "name": "same"}}

    with pytest.raises(ValidationError, match="first and second share the name same"):
        _pipeline(steps, ["first", "second"])


def test_step_of_an_unregistered_kind_lists_the_registered_ones():
    with pytest.raises(ConfigError, match="registered: cluster_classification"):
        _pipeline({"a": {"kind": "kmeans", "name": "a"}}, ["a"])


def test_step_left_out_of_execution_order_is_dropped_without_being_validated():
    tuned_only = {"min_cluster_size": 12}

    pipeline = _pipeline(
        {"a": {**FILTER, "name": "a"}, "cwc_hdbscan": tuned_only}, ["a"]
    )

    assert list(pipeline.steps) == ["a"]


def test_step_that_runs_without_a_kind_is_named_by_its_key():
    steps = {"a": {**FILTER, "name": "a"}, "cwc_hdbscan": {"min_cluster_size": 12}}

    with pytest.raises(ValidationError, match=r"pipeline\.steps\.cwc_hdbscan has no"):
        _pipeline(steps, ["a", "cwc_hdbscan"])


def test_pipeline_knows_whether_a_step_that_runs_calls_the_llm():
    filters = _pipeline({"a": {**FILTER, "name": "a"}}, ["a"])
    classifies = _pipeline({"c": CLASSIFY}, ["c"])
    switched_off = _pipeline({"c": {**CLASSIFY, "enabled": False}}, ["c"])

    assert (filters.uses_llm, classifies.uses_llm, switched_off.uses_llm) == (
        False,
        True,
        False,
    )


def test_step_that_calls_an_llm_is_refused_when_none_is_configured(preloaded):
    pipeline = _pipeline({"c": CLASSIFY}, ["c"])

    with pytest.raises(ConfigError, match="LLM_MODEL_NAME"):
        PipelineBuilder(pipeline, preloaded).build()


def test_step_that_calls_an_llm_gets_the_configured_client(preloaded, fake_llm):
    pipeline = _pipeline({"c": CLASSIFY}, ["c"])
    llm = fake_llm([])

    built = PipelineBuilder(pipeline, preloaded, llm=llm).build()

    assert (built.processors[0].llm is llm, llm.checks) == (True, 1)


def test_disabled_llm_step_is_built_without_a_client(preloaded):
    pipeline = _pipeline({"c": {**CLASSIFY, "enabled": False}}, ["c"])

    built = PipelineBuilder(pipeline, preloaded).build()

    assert built.processors[0].llm is None


def test_step_whose_input_nothing_before_it_provides_is_refused(preloaded):
    late = {**FILTER, "name": "late", "input_artifacts": {"messages": "early"}}
    pipeline = _pipeline(
        {"late": late, "early": {**FILTER, "name": "early"}}, ["late", "early"]
    )

    with pytest.raises(ConfigError, match="names the messages artifact early"):
        PipelineBuilder(pipeline, preloaded).build()


def test_step_may_read_what_an_earlier_step_writes(preloaded):
    late = {**FILTER, "name": "late", "input_artifacts": {"messages": "early"}}
    pipeline = _pipeline(
        {"late": late, "early": {**FILTER, "name": "early"}}, ["early", "late"]
    )

    built = PipelineBuilder(pipeline, preloaded).build()

    assert [step.name for step in built.processors] == ["early", "late"]


def test_step_that_only_adds_columns_provides_no_artifact_of_its_name(
    preloaded, fake_llm
):
    reads_the_classifier = {
        "kind": "messages_by_clusters_filtering",
        "name": "kept",
        "clusters_query": "cluster_id != -1",
        "input_artifacts": {"messages": "etl_output", "clusters": "topics"},
    }
    pipeline = _pipeline({"c": CLASSIFY, "f": reads_the_classifier}, ["c", "f"])

    with pytest.raises(
        ConfigError, match=r"clusters artifact topics.*available: hdbscan"
    ):
        PipelineBuilder(pipeline, preloaded, llm=fake_llm([])).build()


def test_step_named_like_a_preloaded_artifact_of_its_kind_is_refused(preloaded):
    pipeline = _pipeline({"a": {**FILTER, "name": "etl_output"}}, ["a"])

    with pytest.raises(ConfigError, match="would replace the messages artifact"):
        PipelineBuilder(pipeline, preloaded).build()


def test_missing_preloaded_file_is_refused_when_the_pipeline_is_built(tmp_path):
    preload = {"messages": [{"name": "etl_output", "path": tmp_path / "none.parquet"}]}
    config = ContextConfig.model_validate({"preload": preload})
    pipeline = _pipeline({"a": {**FILTER, "name": "a"}}, ["a"])

    with pytest.raises(DataError, match="no file at"):
        PipelineBuilder(pipeline, config).build()


def test_every_missing_extra_is_named_in_one_command(preloaded, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    steps = {
        "u": {
            "kind": "umap_dimred",
            "name": "u",
            "input_artifacts": {"messages": "etl_output", "embeddings": "e"},
        },
        "c": {
            "kind": "ctfidf_representation",
            "name": "c",
            "input_artifacts": {"messages": "etl_output", "clusters": "hdbscan"},
        },
        "off": {**CLASSIFY, "enabled": False},
    }

    with pytest.raises(ConfigError, match="uv sync --extra ctfidf --extra umap`"):
        PipelineBuilder(_pipeline(steps, ["u", "c", "off"]), preloaded).build()


def test_inputs_of_a_resumed_run_are_checked_against_its_checkpoint(embedded):
    embedded.save_checkpoint()
    resumed = ContextConfig(checkpoint=embedded.get_checkpoint_path())
    reads_what_exists = {**MMR, "input_artifacts": {**MMR["input_artifacts"]}}
    reads_what_exists["input_artifacts"]["clusters"] = "ghost"

    with pytest.raises(ConfigError, match="clusters artifact ghost"):
        PipelineBuilder(_pipeline({"m": reads_what_exists}, ["m"]), resumed).build()


def test_missing_checkpoint_is_refused_when_the_pipeline_is_built(tmp_path):
    pipeline = _pipeline({"a": {**FILTER, "name": "a"}}, ["a"])
    resumed = ContextConfig(checkpoint=tmp_path / "pipeline_checkpoint.json")

    with pytest.raises(DataError, match="no checkpoint"):
        PipelineBuilder(pipeline, resumed).build()


def test_fresh_context_holds_the_preloaded_artifacts_and_the_config(tmp_path):
    path = tmp_path / "messages.parquet"
    pd.DataFrame({"body": ["a", "b"]}).to_parquet(path, index=False)
    preload = {
        "messages": [{"name": "etl_output", "path": path, "text_column": "body"}]
    }
    config = ContextConfig.model_validate({"preload": preload})
    pipeline = _pipeline({"a": {**FILTER, "name": "a"}}, ["a"])
    builder = PipelineBuilder(pipeline, config)

    context = builder.build_context(tmp_path / "run")

    artifact, data = context.artifact_manager.get_artifact(
        ArtifactKey("messages", "etl_output"), return_data=True
    )
    assert (context.working_dir, context.step_id, context.stage, len(data)) == (
        tmp_path / "run",
        -1,
        "initialized",
        2,
    )
    assert (artifact.config.text_column, sorted(context.config)) == (
        "body",
        ["context", "pipeline"],
    )


def test_preloaded_artifact_with_a_field_its_kind_lacks_is_refused(tmp_path):
    preload = {"embeddings": [{"name": "e", "path": tmp_path, "text_column": "t"}]}

    with pytest.raises(ValidationError, match="text_column"):
        ContextConfig.model_validate({"preload": preload})


def test_preload_given_as_one_artifact_and_not_a_list_is_refused(tmp_path):
    preload = {"messages": {"name": "etl_output", "path": tmp_path / "m.parquet"}}

    with pytest.raises(ValidationError, match="must be a list"):
        ContextConfig.model_validate({"preload": preload})


def test_checkpoint_replaces_preload_keeps_its_directory_and_takes_the_new_config(
    embedded, tmp_path
):
    embedded.config = {"pipeline": {"execution_order": ["earlier"]}}
    embedded.save_checkpoint()
    config = ContextConfig(checkpoint=embedded.get_checkpoint_path())
    pipeline = _pipeline({"a": {**FILTER, "name": "a"}}, ["a"])

    context = PipelineBuilder(pipeline, config).build_context(tmp_path / "new")

    assert (context.working_dir, sorted(context.artifact_manager.serialize())) == (
        embedded.working_dir,
        ["embeddings", "messages"],
    )
    assert context.config["pipeline"]["execution_order"] == ["a"]
