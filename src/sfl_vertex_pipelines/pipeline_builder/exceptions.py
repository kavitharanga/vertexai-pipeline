"""Exception types raised by the pipeline_builder subpackage."""

from __future__ import annotations


class PipelineBuilderError(Exception):
    """Base class for all pipeline_builder errors."""


class PipelineCompilationError(PipelineBuilderError):
    """Raised when a pipeline definition fails to compile to a KFP package."""


class PipelineSubmissionError(PipelineBuilderError):
    """Raised when a compiled pipeline fails to submit to Vertex AI."""
