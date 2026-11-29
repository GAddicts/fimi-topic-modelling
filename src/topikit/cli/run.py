"""`topikit-run`: run the clustering pipeline of the composed config.

Usage:

    topikit-run                            # configs/run.yaml
    topikit-run pipeline/recipe=two_stage  # another recipe of configs/pipeline/recipe/
    topikit-run seed=1 run_name=baseline   # Hydra overrides

Writes runs/<run_name>/ with the resolved config and its provenance, one folder per
step, pipeline_checkpoint.json and metadata/ml.json.
"""

import logging

import hydra
import rootutils
import structlog
from omegaconf import DictConfig

from nuikit import runs, seeding
from nuikit.errors import cli_boundary
from nuikit.logging import configure_logging

from topikit import paths
from topikit.builder import PipelineBuilder
from topikit.config import MainConfig
from topikit.llm import openai

# Loads .env and sets PROJECT_ROOT for ${oc.env:...} in configs.
rootutils.setup_root(__file__, indicator=".project-root")

# Libraries that log every HTTP request or progress line at info level.
QUIET_LOGGERS = ("httpx", "httpx2", "urllib3", "BERTopic")

log = structlog.stdlib.get_logger()


@hydra.main(config_path=str(paths.CONFIGS_DIR), config_name="run")
@cli_boundary
def main(dict_cfg: DictConfig) -> None:
    cfg = MainConfig.from_hydra(dict_cfg)
    configure_logging(level=cfg.log_level, fmt=cfg.log_format)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    seeding.seed_everything(cfg.seed, deterministic=cfg.deterministic)

    # Built before the run directory exists: a step that cannot run leaves no run.
    builder = PipelineBuilder(
        cfg.pipeline, cfg.context, llm=openai.from_config(cfg.llm)
    )
    pipeline = builder.build()

    run_dir = runs.start_run(
        cfg, name=cfg.run_name, runs_dir=paths.RUNS_DIR, repo=paths.ROOT
    )
    log.info("run_started", run_dir=str(run_dir), seed=cfg.seed)
    context = pipeline.execute(builder.build_context(run_dir))

    builder.metadata_collector.write(context.working_dir / "metadata" / "ml.json")
