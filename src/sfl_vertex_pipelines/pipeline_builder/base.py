"""Abstract base class standardizing Vertex AI pipeline compilation and submission."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from google.cloud import aiplatform

from sfl_vertex_pipelines.pipeline_builder.runner import compile_pipeline, submit_pipeline
from sfl_vertex_pipelines.utils.config_schemas import PipelineConfig
from sfl_vertex_pipelines.utils.logging_utils import get_logger

logger = get_logger(__name__)


class BasePipeline(ABC):
    """Base class standardizing Vertex AI pipeline definition, compilation, and submission.

    Subclasses implement :meth:`define` to return a ``@dsl.pipeline``-decorated
    function describing the DAG; this base class handles compiling that
    function to a KFP package and submitting it to Vertex AI using the
    project's standard conventions (``pipeline_root``, service account,
    caching, labels) sourced from a single :class:`PipelineConfig`, so
    subclasses never repeat that boilerplate. Compilation and submission
    themselves are delegated to the module-level
    :func:`~sfl_vertex_pipelines.pipeline_builder.runner.compile_pipeline` and
    :func:`~sfl_vertex_pipelines.pipeline_builder.runner.submit_pipeline`
    helpers shared with :class:`~sfl_vertex_pipelines.pipeline_builder.runner.PipelineRunner`.

    Attributes:
        config: The :class:`PipelineConfig` this pipeline compiles and
            submits against.

    Example:
        >>> class ChurnTrainingPipeline(BasePipeline):
        ...     def define(self):
        ...         @dsl.pipeline(
        ...             name=self.config.pipeline_name,
        ...             description=self.config.pipeline_description,
        ...         )
        ...         def pipeline(table_id: str) -> None:
        ...             extract_task = extract_bigquery_table(
        ...                 project=self.config.project_id, table_id=table_id
        ...             )
        ...             validate_dataset(
        ...                 input_dataset=extract_task.outputs["output_dataset"],
        ...                 max_null_fraction=0.1,
        ...                 min_row_count=1000,
        ...             )
        ...         return pipeline
        >>> pipeline = ChurnTrainingPipeline(config)
        >>> job = pipeline.run(parameter_values={"table_id": "proj.ds.table"})
    """

    def __init__(self, config: PipelineConfig) -> None:
        """Initialize the pipeline with its configuration.

        Args:
            config: Project, region, pipeline_root, and submission settings.
        """
        self.config = config
        self._compiled_path: Path | None = None

    @abstractmethod
    def define(self) -> Callable[..., None]:
        """Return the ``@dsl.pipeline``-decorated function defining this pipeline's DAG.

        Returns:
            A callable produced by ``kfp.dsl.pipeline(...)`` describing the
            pipeline's steps and their wiring.
        """
        raise NotImplementedError

    def compile(self, output_path: str | Path | None = None) -> Path:
        """Compile this pipeline's definition into a KFP YAML package.

        Args:
            output_path: Destination file path. Defaults to
                ``./{pipeline_name}.yaml`` in the current working directory.

        Returns:
            The path the pipeline package was written to.

        Raises:
            PipelineCompilationError: If compilation fails, e.g. due to a
                malformed DAG or invalid component input/output wiring.
        """
        path = compile_pipeline(self.define(), self.config.pipeline_name, output_path)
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
        """Submit this pipeline to Vertex AI as a ``PipelineJob``.

        Compiles the pipeline first if ``compiled_path`` is not given and no
        prior :meth:`compile` call has been made in this process.

        Args:
            parameter_values: Runtime values for the pipeline function's parameters.
            compiled_path: Reuse an already-compiled package instead of recompiling.
            experiment: Optional Vertex AI Experiment name to associate the run with.
            sync: If ``True``, block until the pipeline run completes.

        Returns:
            The submitted ``aiplatform.PipelineJob``.

        Raises:
            PipelineSubmissionError: If submission to Vertex AI fails.
        """
        package_path = (
            Path(compiled_path) if compiled_path else (self._compiled_path or self.compile())
        )
        return submit_pipeline(
            package_path,
            self.config,
            parameter_values=parameter_values,
            experiment=experiment,
            sync=sync,
        )

    def run(
        self,
        parameter_values: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> aiplatform.PipelineJob:
        """Compile and submit this pipeline, blocking until it completes.

        Convenience wrapper equivalent to ``submit(parameter_values, sync=True, **kwargs)``.

        Args:
            parameter_values: Runtime values for the pipeline function's parameters.
            **kwargs: Forwarded to :meth:`submit` (e.g. ``experiment``, ``compiled_path``).

        Returns:
            The completed ``aiplatform.PipelineJob``.
        """
        return self.submit(parameter_values, sync=True, **kwargs)
