"""Reusable Vertex AI / KFP v2 pipeline framework: base classes, components, and a runner.

Typical usage::

    from sfl_vertex_pipelines.pipeline_builder import BasePipeline
    from sfl_vertex_pipelines.pipeline_builder.components import (
        apply_resources, extract_bigquery_table, make_python_component, validate_dataset,
    )
"""

from __future__ import annotations

from sfl_vertex_pipelines.pipeline_builder.base import BasePipeline
from sfl_vertex_pipelines.pipeline_builder.exceptions import (
    PipelineBuilderError,
    PipelineCompilationError,
    PipelineSubmissionError,
)
from sfl_vertex_pipelines.pipeline_builder.runner import (
    PipelineRunner,
    compile_pipeline,
    load_callable,
    submit_pipeline,
)
from sfl_vertex_pipelines.pipeline_builder.staged_pipeline import (
    BatchPipelineConfig,
    ConfigDrivenBatchPipeline,
    ConfigurationError,
    ExecutionMode,
    GenericBatchPipeline,
    StageConfig,
    load_batch_pipeline_config,
)

__all__ = [
    "BasePipeline",
    "BatchPipelineConfig",
    "ConfigDrivenBatchPipeline",
    "ConfigurationError",
    "ExecutionMode",
    "GenericBatchPipeline",
    "PipelineBuilderError",
    "PipelineCompilationError",
    "PipelineRunner",
    "PipelineSubmissionError",
    "StageConfig",
    "compile_pipeline",
    "load_batch_pipeline_config",
    "load_callable",
    "submit_pipeline",
]
