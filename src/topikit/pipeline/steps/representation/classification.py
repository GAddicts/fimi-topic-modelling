"""`cluster_classification` step: an LLM assigns each cluster one category."""

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self

import structlog
from attrs import define
from pydantic import Field, field_validator, model_validator
lazy from thefuzz import fuzz

from nuikit.config import Schema
from nuikit.errors import ConfigError, DataError

from topikit.pipeline.artifacts import ArtifactKey, ClustersArtifact
from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.steps.base import AugmentationProcessor, ProcessorOutput
from topikit.pipeline.steps.base_config import (
    AugmentationProcessorConfig,
    artifact_input,
)
from topikit.pipeline.steps.factory import ProcessorFactory

log = structlog.stdlib.get_logger()

_TAG = re.compile(r"\[(KEYWORDS|DOCUMENTS|CATEGORIES)\]")


class CategoriesConfig(Schema):
    """Categories a cluster can get, by name with an explanation for the model."""

    topics: dict[str, str] = Field(
        description="category name: explanation given to the model"
    )
    topics_for_cleaning_with_clustering: dict[str, str] = Field(
        description="categories whose clusters a later filter removes by "
        "`category_type`; the step itself removes nothing"
    )

    @model_validator(mode="after")
    def _names_differ(self) -> Self:
        names = [*self.topics, *self.topics_for_cleaning_with_clustering]
        seen: set[str] = set()
        for name in names:
            if _normalize(name) in seen:
                raise ValueError(
                    f"category {name} is defined twice; names must differ by more "
                    "than case and quotes, across both groups"
                )
            seen.add(_normalize(name))
        return self


class ClusterClassificationConfig(AugmentationProcessorConfig):
    """Settings of the `cluster_classification` step."""

    system_prompt: str
    user_prompt: str = Field(
        description="may hold the tags [KEYWORDS], [DOCUMENTS] and [CATEGORIES]"
    )
    tool_description: dict[str, Any] = Field(
        default={
            "name": "return_label",
            "description": "Return the category of the cluster.",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            },
        },
        description="function the model must call, whose `label` argument is read; "
        "the step limits `label` to the category names with an `enum`",
    )
    keywords: str = Field(description="name of the step that added top_words")
    documents: str = Field(description="name of the step that added top_docs")
    categories: CategoriesConfig
    min_match_score: int = Field(
        default=90,
        ge=0,
        le=100,
        description="least fuzz.ratio, ignoring case and quotes, at which a label "
        "that is not a category name counts as the closest one",
    )
    max_failed_share: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description="share of the LLM requests without a label above which the step "
        "fails; below it, their clusters get no topic",
    )

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        clusters: str = artifact_input(ClustersArtifact, primary=True)

    input_artifacts: InputArtifacts

    @field_validator("tool_description")
    @classmethod
    def _has_a_label(cls, tool: dict[str, Any]) -> dict[str, Any]:
        properties = tool.get("parameters", {}).get("properties", {})
        if not isinstance(tool.get("name"), str) or "label" not in properties:
            raise ValueError(
                "tool_description needs a `name` and a `label` under "
                "parameters.properties"
            )
        return tool


@ProcessorFactory.register("cluster_classification")  # Outermost: attrs replaces it.
@define
class ClusterClassification(AugmentationProcessor[ClusterClassificationConfig]):
    """Step that adds `topic` and `category_type` columns to the clusters table.

    A cluster whose request failed, or whose label is no category, gets neither.
    """

    extra: ClassVar[str | None] = "llm"
    requires: ClassVar[tuple[str, ...]] = ("thefuzz",)
    uses_llm: ClassVar[bool] = True

    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]:
        if self.llm is None:
            raise RuntimeError(f"step {self.name} was built without an LLM client")
        clusters_art = context.artifact_manager.get_table(input_keys["clusters"])
        clusters_df = clusters_art.get_data()
        groups = self.config.categories.model_dump()
        names = [name for topics in groups.values() for name in topics]
        description = "".join(describe_categories(topics) for topics in groups.values())

        wanted = {
            "keywords": f"{self.config.keywords}:top_words",
            "documents": f"{self.config.documents}:top_docs",
        }
        for setting, column in wanted.items():
            if column not in clusters_df:
                suffix = column.rpartition(":")[2]
                there = [c for c in map(str, clusters_df.columns) if c.endswith(suffix)]
                raise ConfigError(
                    f"step {self.name}: {setting} names a step that added no "
                    f"column {column}; the clusters have {', '.join(there) or 'none'}"
                )
        keywords = clusters_df[wanted["keywords"]].tolist()
        docs = clusters_df[wanted["documents"]].tolist()
        # A cluster that the keyword or document step did not see has nothing to
        # show the model.
        described = [
            i
            for i, (words, texts) in enumerate(zip(keywords, docs, strict=True))
            if _is_listed(words) and _is_listed(texts)
        ]
        prompts = [
            build_prompt(
                self.config.user_prompt,
                keywords=keywords[i],
                docs=docs[i],
                categories=description,
            )
            for i in described
        ]

        answers = self.llm.call_tool(
            prompts,
            system_prompt=self.config.system_prompt,
            tool=limit_labels(self.config.tool_description, names),
        )
        if len(answers) != len(prompts):
            raise RuntimeError(
                f"the LLM client gave {len(answers)} answers to {len(prompts)} prompts"
            )

        labels = [(answer or {}).get("label") for answer in answers]
        n_failed = sum(not isinstance(label, str) for label in labels)
        if prompts and n_failed / len(prompts) > self.config.max_failed_share:
            raise DataError(
                f"step {self.name}: {n_failed} of {len(prompts)} requests to the LLM "
                "gave no label, more than max_failed_share allows; see the "
                "llm_request_failed warnings above, then run again"
            )

        topics: list[str | None] = [None] * len(clusters_df)
        for i, label in zip(described, labels, strict=True):
            if isinstance(label, str):
                topics[i] = match_topic(
                    label, names, min_score=self.config.min_match_score
                )
        category_types = [
            next((group for group, members in groups.items() if topic in members), None)
            for topic in topics
        ]
        clusters_art.add_columns(
            {
                "cluster_id": clusters_df["cluster_id"].tolist(),
                "topic": topics,
                "category_type": category_types,
            },
            merge_on="cluster_id",
            processor_name=self.name,
        )

        n_unmatched = sum(
            isinstance(label, str) and topics[i] is None
            for i, label in zip(described, labels, strict=True)
        )
        self.collect_metadata("n_failed_requests", n_failed)
        self.collect_metadata("n_unmatched_labels", n_unmatched)
        self.collect_metadata("n_undescribed_clusters", len(topics) - len(described))
        return None, context


def describe_categories(topics: Mapping[str, str]) -> str:
    """Return the prompt text that lists each category with its explanation."""
    return "".join(
        f"\nCategory ID: `{name}`\nExplanation: {explanation}\n"
        for name, explanation in topics.items()
    )


def build_prompt(
    template: str, *, keywords: Sequence[str], docs: Sequence[str], categories: str
) -> str:
    """Fill the [KEYWORDS], [DOCUMENTS] and [CATEGORIES] tags of `template`.

    A tag that a document or a keyword happens to contain stays as it is.
    """
    values = {
        "KEYWORDS": "[" + ", ".join(keywords) + "]",
        "DOCUMENTS": "\n\n".join(
            f"{i} -- {doc}" for i, doc in enumerate(docs, start=1)
        ),
        "CATEGORIES": categories,
    }
    return _TAG.sub(lambda tag: values[tag.group(1)], template)


def limit_labels(tool: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    """Return `tool` with its `label` argument limited to `names` by an `enum`."""
    limited = copy.deepcopy(dict(tool))
    limited["parameters"]["properties"]["label"]["enum"] = list(names)
    return limited


def match_topic(label: str, topics: Sequence[str], *, min_score: int) -> str | None:
    """Return the topic `label` names, ignoring case, quotes and backticks.

    A label that is no topic counts as the closest one whose fuzz.ratio reaches
    `min_score`; None if there is none.
    """
    wanted = _normalize(label)
    best_match, best_score = None, min_score - 1
    for topic in topics:
        name = _normalize(topic)
        if name == wanted:
            return topic
        score = fuzz.ratio(wanted, name)
        if score > best_score:
            best_match, best_score = topic, score
    return best_match


def _normalize(name: str) -> str:
    """Return `name` as models vary it least: no quotes around it, one case."""
    return name.strip().strip("`'\"").strip().rstrip(".").casefold()


def _is_listed(cell: object) -> bool:
    """Return whether a table cell holds a list of words or texts, not a gap."""
    return cell is not None and not isinstance(cell, float)
