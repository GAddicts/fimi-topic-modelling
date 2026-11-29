"""`cluster_classification` step: an LLM assigns each cluster one category."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import structlog
from attrs import define
from pydantic import Field
lazy from thefuzz import fuzz

from nuikit.config import Schema

from topikit.artifacts import ArtifactKey, ClustersArtifact
from topikit.context import ProcessingContext
from topikit.processors.base import AugmentationProcessor, ProcessorOutput
from topikit.processors.base_config import AugmentationProcessorConfig, artifact_input
from topikit.processors.factory import ProcessorFactory

log = structlog.stdlib.get_logger()

# What the model answers when no category fits, and what a failed request counts as.
FALLBACK_LABEL = "Other"


class CategoriesConfig(Schema):
    """Categories a cluster can get, by name with an explanation for the model."""

    topics: dict[str, str] = Field(
        description="category name: explanation given to the model"
    )
    topics_for_cleaning_with_clustering: dict[str, str] = Field(
        description="categories whose clusters a later filter removes by "
        "`category_type`; the step itself removes nothing"
    )


class ClusterClassificationConfig(AugmentationProcessorConfig):
    """Settings of the `cluster_classification` step."""

    system_prompt: str
    user_prompt: str = Field(
        description="may hold the tags [KEYWORDS], [DOCUMENTS] and [CATEGORIES]"
    )
    tool_description: dict[str, Any] = Field(
        default={
            "name": "return_label",
            "description": "Return a concise, human-readable topic label.",
            "parameters": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            },
        },
        description="function the model must call, whose `label` argument is read",
    )
    keywords: str = Field(description="name of the step that added top_words")
    documents: str = Field(description="name of the step that added top_docs")
    categories: CategoriesConfig
    min_match_score: int = Field(
        default=90,
        ge=0,
        le=100,
        description="fuzz.ratio a label must exceed to count as a category",
    )

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        clusters: str = artifact_input(ClustersArtifact, primary=True)

    input_artifacts: InputArtifacts


@ProcessorFactory.register("cluster_classification")  # Outermost: attrs replaces it.
@define
class ClusterClassification(AugmentationProcessor[ClusterClassificationConfig]):
    """Step that adds `topic` and `category_type` columns to the clusters table."""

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
        categories = self.config.categories
        groups = categories.model_dump()
        description = "".join(describe_categories(topics) for topics in groups.values())
        keywords = clusters_df[f"{self.config.keywords}:top_words"]
        docs = clusters_df[f"{self.config.documents}:top_docs"]
        prompts = [
            build_prompt(
                self.config.user_prompt,
                keywords=row_keywords,
                docs=row_docs,
                categories=description,
            )
            for row_keywords, row_docs in zip(keywords, docs, strict=True)
        ]

        answers = self.llm.call_tool(
            prompts,
            system_prompt=self.config.system_prompt,
            tool=self.config.tool_description,
        )

        names = [name for topics in groups.values() for name in topics]
        topics = [
            match_topic(
                (answer or {}).get("label", FALLBACK_LABEL),
                names,
                min_score=self.config.min_match_score,
            )
            for answer in answers
        ]
        # None: the label matched no category, so the cluster has no type either.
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

        self.collect_metadata("n_failed_requests", sum(a is None for a in answers))
        self.collect_metadata("n_unmatched_labels", sum(t is None for t in topics))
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
    """Fill the [KEYWORDS], [DOCUMENTS] and [CATEGORIES] tags of `template`."""
    numbered = "\n\n".join(f"{i} -- {doc}" for i, doc in enumerate(docs, start=1))
    return (
        template.replace("[KEYWORDS]", "[" + ", ".join(keywords) + "]")
        .replace("[DOCUMENTS]", numbered)
        .replace("[CATEGORIES]", categories)
    )


def match_topic(label: str, topics: Sequence[str], *, min_score: int) -> str | None:
    """Return the topic closest to `label`; None if no fuzz.ratio tops `min_score`."""
    best_match, best_score = None, min_score
    for topic in topics:
        score = fuzz.ratio(label, topic)
        if score > best_score:
            best_match, best_score = topic, score
    return best_match
