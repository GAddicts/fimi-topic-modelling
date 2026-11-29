"""The builder turns configs into steps in execution order and a starting context."""

import pandas as pd
import pytest
from pydantic import ValidationError

from nuikit.errors import ConfigError

from topikit.artifacts import ArtifactKey
from topikit.builder import ContextConfig, PipelineBuilder, PipelineConfig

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


PRELOADED = ContextConfig.model_validate(
    {
        "preload": {
            "messages": [{"name": "etl_output", "path": "messages.parquet"}],
            "clusters": [{"name": "hdbscan", "path": "clusters.parquet"}],
        }
    }
)


def _pipeline(steps, execution_order) -> PipelineConfig:
    return PipelineConfig.model_validate(
        {"steps": steps, "execution_order": execution_order}
    )


def test_steps_are_built_in_execution_order_with_their_own_config_class():
    pipeline = _pipeline(
        {"first": {**FILTER, "name": "a"}, "second": {**FILTER, "name": "b"}},
        ["second", "first"],
    )
    builder = PipelineBuilder(pipeline, PRELOADED)

    built = builder.build()

    assert [step.name for step in built.processors] == ["b", "a"]
    assert (
        type(pipeline.steps["first"]).__name__,
        built.processors[0].metadata_collector is builder.metadata_collector,
    ) == ("MessagesByLinkFilteringConfig", True)


def test_execution_order_naming_an_undefined_step_is_refused():
    with pytest.raises(ValidationError, match="names ghost"):
        _pipeline({"a": {**FILTER, "name": "a"}}, ["ghost"])


def test_step_of_an_unregistered_kind_lists_the_registered_ones():
    with pytest.raises(ConfigError, match="registered: cluster_classification"):
        _pipeline({"a": {"kind": "kmeans", "name": "a"}}, ["a"])


def test_step_left_out_of_execution_order_is_dropped_without_being_validated():
    tuned_only = {"min_cluster_size": 12}

    pipeline = _pipeline(
        {"a": {**FILTER, "name": "a"}, "cwc_hdbscan": tuned_only}, ["a"]
    )

    assert list(pipeline.steps) == ["a"]


def test_step_that_calls_an_llm_is_refused_when_none_is_configured():
    pipeline = _pipeline({"c": CLASSIFY}, ["c"])

    with pytest.raises(ConfigError, match=r"llm\.model"):
        PipelineBuilder(pipeline, PRELOADED).build()


def test_step_that_calls_an_llm_gets_the_configured_client(fake_llm):
    pipeline = _pipeline({"c": CLASSIFY}, ["c"])
    llm = fake_llm([])

    built = PipelineBuilder(pipeline, PRELOADED, llm=llm).build()

    assert (built.processors[0].llm is llm, llm.checks) == (True, 1)


def test_disabled_llm_step_is_built_without_a_client():
    pipeline = _pipeline({"c": {**CLASSIFY, "enabled": False}}, ["c"])

    built = PipelineBuilder(pipeline, PRELOADED).build()

    assert built.processors[0].llm is None


def test_step_whose_input_nothing_before_it_provides_is_refused():
    late = {**FILTER, "name": "late", "input_artifacts": {"messages": "early"}}
    pipeline = _pipeline(
        {"late": late, "early": {**FILTER, "name": "early"}}, ["late", "early"]
    )

    with pytest.raises(ConfigError, match="names the messages artifact early"):
        PipelineBuilder(pipeline, PRELOADED).build()


def test_step_may_read_what_an_earlier_step_writes():
    late = {**FILTER, "name": "late", "input_artifacts": {"messages": "early"}}
    pipeline = _pipeline(
        {"late": late, "early": {**FILTER, "name": "early"}}, ["early", "late"]
    )

    built = PipelineBuilder(pipeline, PRELOADED).build()

    assert [step.name for step in built.processors] == ["early", "late"]


def test_inputs_are_not_checked_when_a_checkpoint_provides_the_artifacts(tmp_path):
    pipeline = _pipeline({"a": {**FILTER, "name": "a"}}, ["a"])
    resumed = ContextConfig(checkpoint=tmp_path / "pipeline_checkpoint.json")

    built = PipelineBuilder(pipeline, resumed).build()

    assert len(built.processors) == 1


def test_fresh_context_holds_the_preloaded_artifacts_and_the_config(tmp_path):
    path = tmp_path / "messages.parquet"
    pd.DataFrame({"body": ["a", "b"]}).to_parquet(path, index=False)
    preload = {
        "messages": [{"name": "etl_output", "path": path, "text_column": "body"}]
    }
    config = ContextConfig.model_validate({"preload": preload})
    builder = PipelineBuilder(PipelineConfig(), config)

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


def test_checkpoint_replaces_preload_and_keeps_its_own_working_directory(
    embedded, tmp_path
):
    embedded.save_checkpoint()
    config = ContextConfig(checkpoint=embedded.get_checkpoint_path())

    context = PipelineBuilder(PipelineConfig(), config).build_context(tmp_path / "new")

    assert (context.working_dir, sorted(context.artifact_manager.serialize())) == (
        embedded.working_dir,
        ["embeddings", "messages"],
    )
