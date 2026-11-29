"""`ctfidf_representation` step: top words per cluster by class-based TF-IDF."""

import itertools
from typing import Any, ClassVar, Literal, cast

import numpy as np
import structlog
from attrs import define, field
from pydantic import Field, PositiveInt
lazy import pandas as pd
lazy from bertopic.vectorizers import ClassTfidfTransformer
lazy from scipy.sparse import csr_matrix
lazy from sklearn.feature_extraction.text import CountVectorizer

from nuikit.config import Schema

from topikit.artifacts import ArtifactKey, ClustersArtifact, MessagesArtifact
from topikit.artifacts.types.dataframes import read_links
from topikit.context import ProcessingContext
from topikit.processors.base import AugmentationProcessor, ProcessorOutput
from topikit.processors.base_config import AugmentationProcessorConfig, artifact_input
from topikit.processors.factory import ProcessorFactory

log = structlog.stdlib.get_logger()


class CTFIDFRepresentationConfig(AugmentationProcessorConfig):
    """Settings of the `ctfidf_representation` step."""

    top_n_words: PositiveInt = 10

    seed_words: list[str] | None = Field(
        default=None,
        description="lowercase words whose IDF is multiplied by seed_multiplier",
    )
    seed_multiplier: float = Field(default=10.0, ge=1.0)
    bm25_weighting: bool = True
    reduce_frequent_words: bool = Field(
        default=False, description="true: square root of the term frequencies"
    )

    max_features: int | None = Field(default=None, description="null: no limit")
    ngram_range: tuple[int, int] = (1, 3)
    min_df: float = Field(
        default=0.1, description="up to 1: share of clusters; above: their number"
    )
    max_df: float = Field(
        default=0.8, description="up to 1: share of clusters; above: their number"
    )
    stop_words: Literal["english"] | None = Field(
        default="english", description="null: keep every word"
    )

    class InputArtifacts(Schema):
        """Artifacts the step reads."""

        clusters: str = artifact_input(ClustersArtifact, primary=True)
        messages: str = artifact_input(MessagesArtifact)

    input_artifacts: InputArtifacts


# TODO: double-check the logic against BERTopic; ported as it was, flagged there.
@ProcessorFactory.register("ctfidf_representation")  # Outermost: attrs replaces it.
@define
class CTFIDFRepresentation(AugmentationProcessor[CTFIDFRepresentationConfig]):
    """Step that adds a `top_words` column to the clusters table."""

    extra: ClassVar[str | None] = "ctfidf"
    requires: ClassVar[tuple[str, ...]] = ("bertopic",)

    _vectorizer: Any = field(default=None, init=False)
    _ctfidf_model: Any = field(default=None, init=False)

    @property
    def vectorizer(self) -> CountVectorizer:
        """The count vectorizer, built on first use."""
        if self._vectorizer is None:
            min_df, max_df = self.config.min_df, self.config.max_df
            self._vectorizer = CountVectorizer(
                max_features=self.config.max_features,
                ngram_range=self.config.ngram_range,
                # `CountVectorizer` reads an int as a count and a float as a share.
                min_df=int(min_df) if min_df > 1 else min_df,  # pyright: ignore[reportArgumentType]
                max_df=int(max_df) if max_df > 1 else max_df,
                stop_words=self.config.stop_words,
            )
        return self._vectorizer

    @property
    def ctfidf_model(self) -> ClassTfidfTransformer:
        """The c-TF-IDF transformer, built on first use."""
        if self._ctfidf_model is None:
            self._ctfidf_model = ClassTfidfTransformer(
                seed_words=self.config.seed_words,
                seed_multiplier=self.config.seed_multiplier,
                bm25_weighting=self.config.bm25_weighting,
                reduce_frequent_words=self.config.reduce_frequent_words,
            )
        return self._ctfidf_model

    def process(
        self,
        input_keys: dict[str, ArtifactKey],
        output_key: ArtifactKey | None,
        context: ProcessingContext,
    ) -> tuple[ProcessorOutput | None, ProcessingContext]:
        joined_texts = self._prepare_input(input_keys, context)

        counts = self.vectorizer.fit_transform(joined_texts["text"].to_list())
        words = self.vectorizer.get_feature_names_out()

        multiplier = None
        if self.config.seed_words:
            seeds = set(self.config.seed_words)
            multiplier = np.array(
                [self.config.seed_multiplier if word in seeds else 1 for word in words]
            )

        # `fit` takes None as "no multiplier", which its annotation leaves out.
        self._ctfidf_model = self.ctfidf_model.fit(counts, multiplier=multiplier)  # pyright: ignore[reportArgumentType]
        ctfidf_matrix = self.ctfidf_model.transform(counts)  # pyright: ignore[reportArgumentType]
        log.info("ctfidf_fitted", shape=ctfidf_matrix.shape)

        top_words = extract_top_words(
            ctfidf_matrix, words, top_n=self.config.top_n_words
        )

        clusters_art = context.artifact_manager.get_table(input_keys["clusters"])
        clusters_art.add_columns(
            {"cluster_id": joined_texts["id"].tolist(), "top_words": top_words},
            merge_on="cluster_id",
            processor_name=self.name,
        )

        self.collect_metadata("vocabulary_size", len(words))
        self.collect_metadata("top_n_words", self.config.top_n_words)
        return None, context

    def _prepare_input(
        self, input_keys: dict[str, ArtifactKey], context: ProcessingContext
    ) -> pd.DataFrame:
        """Return one row per cluster: its `id` and its messages joined as `text`."""
        messages_art, messages_df = context.artifact_manager.get_artifact(
            input_keys["messages"], return_data=True
        )
        clusters_art, _ = context.artifact_manager.get_artifact(input_keys["clusters"])

        links = read_links(messages_df, clusters_art.link_name)
        links["text"] = messages_df[messages_art.config.text_column].to_numpy()
        joined = links.dropna(subset=["id"]).groupby(by="id", as_index=False)
        return cast("pd.DataFrame", joined.agg({"text": " ".join}))


def extract_top_words(
    ctfidf_matrix: csr_matrix, feature_names: np.ndarray, *, top_n: int
) -> list[list[str]]:
    """Return the `top_n` highest-scored words of each row, best first.

    Words with a zero score are left out, so a row can give fewer.
    """
    matrix = ctfidf_matrix.tocsr()
    results: list[list[str]] = []
    for start, end in itertools.pairwise(matrix.indptr):
        scores, columns = matrix.data[start:end], matrix.indices[start:end]
        top_idx = np.argsort(scores)[-top_n:][::-1]
        results.append([str(feature_names[columns[i]]) for i in top_idx])
    return results
