"""Standalone pipeline compilation/submission helpers and the ``PipelineRunner`` class.

:class:`~sfl_vertex_pipelines.pipeline_builder.base.BasePipeline` wraps these
same functions for the common class-based workflow; this module exposes them
directly for callers (notably the ``sfl-pipeline`` CLI) that only have a bare
``@dsl.pipeline`` function and a :class:`PipelineConfig`, without a
``BasePipeline`` subclass.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from google.cloud import aiplatform
from kfp import compiler

from sfl_vertex_pipelines.pipeline_builder.exceptions import (
    PipelineCompilationError,
    PipelineSubmissionError,
)
from sfl_vertex_pipelines.utils.config_schemas import PipelineConfig
from sfl_vertex_pipelines.utils.logging_utils import get_logger

logger = get_logger(__name__)


def compile_pipeline(
    pipeline_func: Callable[..., None],
    pipeline_name: str,
    output_path: str | Path | None = None,
) -> Path:
    """Compile a ``@dsl.pipeline``-decorated function into a KFP YAML package.

    Args:
        pipeline_func: The pipeline function to compile.
        pipeline_name: Used only to derive the default ``output_path``.
        output_path: Destination file path. Defaults to ``./{pipeline_name}.yaml``.

    Returns:
        The path the pipeline package was written to.

    Raises:
        PipelineCompilationError: If compilation fails.
    """
    path = Path(output_path) if output_path else Path(f"{pipeline_name}.yaml")
    try:
        compiler.Compiler().compile(pipeline_func=pipeline_func, package_path=str(path))
    except Exception as exc:
        raise PipelineCompilationError(
            f"Failed to compile pipeline '{pipeline_name}': {exc}"
        ) from exc
    logger.info("Compiled pipeline '%s' to %s", pipeline_name, path)
    return path


def submit_pipeline(
    package_path: str | Path,
    config: PipelineConfig,
    *,
    parameter_values: dict[str, Any] | None = None,
    experiment: str | None = None,
    sync: bool = False,
) -> aiplatform.PipelineJob:
    """Submit a compiled KFP package to Vertex AI as a ``PipelineJob``.

    Args:
        package_path: Path to a compiled pipeline YAML package, as produced
            by :func:`compile_pipeline`.
        config: Project, region, pipeline_root, and submission settings.
        parameter_values: Runtime values for the pipeline function's parameters.
        experiment: Optional Vertex AI Experiment name to associate the run with.
        sync: If ``True``, block until the pipeline run completes.

    Returns:
        The submitted ``aiplatform.PipelineJob``.

    Raises:
        PipelineSubmissionError: If submission to Vertex AI fails.
    """
    aiplatform.init(project=config.project_id, location=config.region)

    job = aiplatform.PipelineJob(
        display_name=config.pipeline_name,
        template_path=str(package_path),
        pipeline_root=config.pipeline_root,
        parameter_values=parameter_values or {},
        enable_caching=config.enable_caching,
        labels=config.labels or None,
        project=config.project_id,
        location=config.region,
    )

    try:
        job.submit(
            service_account=config.service_account,
            network=config.network,
            experiment=experiment,
        )
    except Exception as exc:
        raise PipelineSubmissionError(
            f"Failed to submit pipeline '{config.pipeline_name}': {exc}"
        ) from exc

    logger.info("Submitted PipelineJob '%s'", config.pipeline_name)

    if sync:
        job.wait()  # type: ignore[no-untyped-call]

    return job


def load_callable(reference: str) -> Callable[..., Any]:
    """Dynamically import a callable from a ``"module.path:attribute"`` reference.

    Used by the ``sfl-pipeline`` CLI so pipelines can be compiled/submitted
    without writing a Python driver script, e.g.::

        sfl-pipeline compile --pipeline my_project.pipelines.churn:pipeline --output churn.yaml

    Also used by :mod:`~sfl_vertex_pipelines.pipeline_builder.staged_pipeline` to
    dynamically load each config-driven pipeline stage's entrypoint function
    from a ``pipeline_config.yaml``.

    Args:
        reference: A string of the form ``"dotted.module.path:attribute_name"``.

    Returns:
        The resolved attribute (expected to be a callable: a ``@dsl.pipeline``-
        decorated function, a zero-arg callable returning one, or a plain stage
        function for :class:`~sfl_vertex_pipelines.pipeline_builder.staged_pipeline.StageConfig`).

    Raises:
        ValueError: If ``reference`` is not in ``"module:attribute"`` form.
        ImportError: If the module cannot be imported.
        AttributeError: If the attribute does not exist on the module.
    """
    if ":" not in reference:
        raise ValueError(f"Reference '{reference}' must be in 'module.path:attribute' form")
    module_path, _, attr_name = reference.partition(":")
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)  # type: ignore[no-any-return]


class PipelineRunner:
    """Compiles and submits a raw ``@dsl.pipeline`` function against a :class:`PipelineConfig`.

    Prefer :class:`~sfl_vertex_pipelines.pipeline_builder.base.BasePipeline`
    for new pipelines -- it gives each pipeline a dedicated class. Use
    ``PipelineRunner`` directly when a pipeline is already defined as a plain
    function (e.g. loaded dynamically by the CLI) and wrapping it in a class
    would add nothing.
    """

    def __init__(self, pipeline_func: Callable[..., None], config: PipelineConfig) -> None:
        """Initialize the runner.

        Args:
            pipeline_func: The ``@dsl.pipeline``-decorated function to run.
            config: Project, region, pipeline_root, and submission settings.
        """
        self.pipeline_func = pipeline_func
        self.config = config
        self._compiled_path: Path | None = None

    def compile(self, output_path: str | Path | None = None) -> Path:
        """Compile the wrapped pipeline function. See :func:`compile_pipeline`."""
        path = compile_pipeline(self.pipeline_func, self.config.pipeline_name, output_path)
        self._compiled_path = path
        return path

    def submit(
        self,
        parameter_values: dict[str, Any] | None = None,
        *,
        compiled_path: str | Path | None = None,
        experiment: str | None = None,
        sync: bool = False,
    ) -> aiplatform.PipelineJob:
        """Compile (if needed) and submit the wrapped pipeline. See :func:`submit_pipeline`."""
        path = Path(compiled_path) if compiled_path else (self._compiled_path or self.compile())
        return submit_pipeline(
            path,
            self.config,
            parameter_values=parameter_values,
            experiment=experiment,
            sync=sync,
        )

    def run(
        self, parameter_values: dict[str, Any] | None = None, **kwargs: Any
    ) -> aiplatform.PipelineJob:
        """Compile and submit synchronously. Equivalent to ``submit(..., sync=True)``."""
        return self.submit(parameter_values, sync=True, **kwargs)
