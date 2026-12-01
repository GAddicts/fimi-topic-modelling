"""An artifact client declares its file extension and slices only when asked."""

import numpy as np
import pytest

from topikit.pipeline.artifacts.clients.base import ArtifactClient
from topikit.pipeline.artifacts.clients.numpy import NumpyClient


def test_concrete_client_without_an_extension_is_refused():
    with pytest.raises(TypeError, match="_file_extension"):

        class _Extensionless(ArtifactClient[list[int]]):
            @classmethod
            def save(cls, artifact, data) -> None: ...

            @classmethod
            def load(cls, artifact) -> list[int]:
                return []

            @classmethod
            def _slice(cls, data, indices) -> list[int]:
                return data


def test_slice_without_indices_returns_the_data_itself():
    data = np.zeros(3)

    assert NumpyClient.slice(data, None) is data
