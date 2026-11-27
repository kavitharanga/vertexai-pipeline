"""sfl-vertex-pipelines: internal MLOps framework for Vertex AI pipelines.

This package standardizes how the SFL Data Science team builds, compiles,
and submits Kubeflow Pipelines (KFP v2) pipelines to Google Cloud Vertex AI.

Subpackages:
    pipeline_builder: Base classes, reusable components, a compiler/submission
        runner, and a config-driven multi-stage batch pipeline
        (``pipeline_builder.staged_pipeline``).
    utils: GCS/BigQuery I/O helpers, structured logging, Vertex AI
        Experiment tracking, and Pydantic configuration schemas.
"""

from __future__ import annotations

try:
    from sfl_vertex_pipelines._version import __version__
except ImportError:  # pragma: no cover - only hit in an unbuilt source checkout
    __version__ = "0.0.0.dev0"

__all__ = ["__version__"]
