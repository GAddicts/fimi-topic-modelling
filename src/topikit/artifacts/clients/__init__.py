"""Artifact clients: one per file format."""

from topikit.artifacts.clients.numpy import NumpyClient
from topikit.artifacts.clients.parquet import ParquetClient

__all__ = ["NumpyClient", "ParquetClient"]
