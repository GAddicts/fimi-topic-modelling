"""Pipeline: runs the steps in order, checkpointing before each one."""

import time
from collections.abc import Sequence
from typing import Any

import structlog
from attrs import define

from topikit.pipeline.context import ProcessingContext
from topikit.pipeline.metadata import MetadataCollector
from topikit.pipeline.steps.base import Processor

log = structlog.stdlib.get_logger()


@define
class Pipeline:
    """Ordered steps of one run and the collector they report to."""

    processors: Sequence[Processor[Any]]
    metadata_collector: MetadataCollector

    def execute(self, context: ProcessingContext) -> ProcessingContext:
        log.info("pipeline_started", n_steps=len(self.processors))

        for index, processor in enumerate(self.processors, start=1):
            if not processor.should_execute(context):
                log.info("step_skipped", index=index, step=processor.name)
                continue
            with structlog.contextvars.bound_contextvars(step=processor.name):
                log.info("step_started", index=index, kind=processor.kind)
                try:
                    context = self.execute_single(processor, context)
                except Exception as e:
                    log.error("step_failed", index=index, error=str(e))
                    raise

        context.save_checkpoint()
        log.info("pipeline_finished")
        return context

    def execute_single(
        self, processor: Processor[Any], context: ProcessingContext
    ) -> ProcessingContext:
        start_s = time.perf_counter()

        context.start_step(processor.name)
        context = processor.execute(context)
        processor.save(context)

        self.metadata_collector.collect(
            processor.name, "execution_time_seconds", time.perf_counter() - start_s
        )
        return context
