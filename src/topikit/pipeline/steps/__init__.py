"""Pipeline steps, a subpackage per category; importing the package registers them."""

from topikit.pipeline.steps import clustering as clustering
from topikit.pipeline.steps import dimred as dimred
from topikit.pipeline.steps import embedding as embedding
from topikit.pipeline.steps import filtering as filtering
from topikit.pipeline.steps import representation as representation
from topikit.pipeline.steps import selection as selection
