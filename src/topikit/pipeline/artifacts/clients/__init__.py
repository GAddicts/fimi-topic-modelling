"""Artifact clients: one per file format."""

from topikit.pipeline.artifacts.clients.numpy import NumpyClient
from topikit.pipeline.artifacts.clients.parquet import ParquetClient

__all__ = ["NumpyClient", "ParquetClient"]
