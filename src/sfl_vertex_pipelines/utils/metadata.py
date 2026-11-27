"""Vertex AI Experiment / Metadata tracking helpers.

Thin wrappers around ``google.cloud.aiplatform`` experiment tracking so
pipeline components and notebook-derived steps can log parameters, metrics,
and artifacts without each call site re-deriving the init/start-run boilerplate.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from google.cloud import aiplatform

from sfl_vertex_pipelines.utils.logging_utils import get_logger

logger = get_logger(__name__)


def init_experiment(
    experiment_name: str,
    *,
    project: str,
    location: str,
    staging_bucket: str | None = None,
) -> None:
    """Initialize the Vertex AI SDK with a target Experiment for this process.

    Must be called once before :func:`start_run` in a given process (each
    pipeline component container is its own process, so this is typically
    called at the top of the component function body).

    Args:
        experiment_name: Vertex AI Experiment name. Created if it does not exist.
        project: GCP project ID.
        location: GCP region, e.g. ``"us-central1"``.
        staging_bucket: Optional ``gs://`` bucket for staging SDK artifacts.
    """
    aiplatform.init(
        project=project,
        location=location,
        experiment=experiment_name,
        staging_bucket=staging_bucket,
    )
    logger.info(
        "Initialized Vertex AI Experiment '%s' in %s/%s", experiment_name, project, location
    )


@contextmanager
def start_run(run_name: str, *, resume: bool = False) -> Iterator[aiplatform.ExperimentRun]:
    """Context manager wrapping an Vertex AI Experiment Run's lifecycle.

    Must be called after :func:`init_experiment`. Ends the run on exit
    (including on exception), so metrics/params logged inside the ``with``
    block are always flushed.

    Args:
        run_name: Unique run name within the active experiment.
        resume: If ``True``, reopen an existing run with this name instead
            of failing when it already exists.

    Yields:
        The active ``aiplatform.ExperimentRun``.

    Example:
        >>> init_experiment("churn-model", project="my-proj", location="us-central1")
        >>> with start_run("train-2026-01-15") as run:
        ...     log_params(run, {"learning_rate": 0.01})
        ...     log_metrics(run, {"auc": 0.91})
    """
    run = aiplatform.start_run(run=run_name, resume=resume)
    logger.info("Started Vertex AI Experiment Run '%s'", run_name)
    try:
        yield run
    finally:
        run.end_run()
        logger.info("Ended Vertex AI Experiment Run '%s'", run_name)


def log_params(run: aiplatform.ExperimentRun, params: dict[str, Any]) -> None:
    """Log hyperparameters / config values to an active experiment run.

    Args:
        run: The active ``aiplatform.ExperimentRun``, as yielded by :func:`start_run`.
        params: Mapping of parameter name to scalar value (str, int, float, bool).
    """
    run.log_params(params)
    logger.info("Logged %d params to run '%s'", len(params), run.name)


def log_metrics(run: aiplatform.ExperimentRun, metrics: dict[str, float | int | str]) -> None:
    """Log evaluation metrics to an active experiment run.

    Args:
        run: The active ``aiplatform.ExperimentRun``, as yielded by :func:`start_run`.
        metrics: Mapping of metric name to a numeric or string value.
    """
    run.log_metrics(metrics)
    logger.info("Logged %d metrics to run '%s'", len(metrics), run.name)


def log_pipeline_job_to_experiment(pipeline_job: aiplatform.PipelineJob) -> None:
    """Associate a submitted PipelineJob with the currently active experiment run.

    Must be called from inside an active :func:`start_run` block: unlike
    :func:`log_params`/:func:`log_metrics`, the underlying
    ``aiplatform.log()`` call operates on the SDK's current run context
    rather than taking an explicit run or experiment name.

    Args:
        pipeline_job: The ``aiplatform.PipelineJob`` to associate (typically
            as returned by ``BasePipeline.submit``/``PipelineRunner.submit``).
    """
    aiplatform.log(pipeline_job=pipeline_job)
    logger.info(
        "Associated PipelineJob '%s' with the active experiment run", pipeline_job.resource_name
    )
