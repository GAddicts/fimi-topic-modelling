"""An artifact class names the client that reads and writes its file."""

import pytest
from attrs import define

from topikit.pipeline.artifacts.base import Artifact, ArtifactConfig


def test_artifact_class_without_a_client_is_refused_when_defined():
    with pytest.raises(TypeError, match="must declare `client`"):

        @define
        class _Clientless(Artifact[ArtifactConfig]):
            def get_data(self, *, ids=None):
                return None
