"""Reusable KFP v2 components and resource-configuration helpers.

Lightweight Python components (:func:`extract_bigquery_table` and
:func:`validate_dataset`) are provided as ready-to-use pipeline steps for the
most common data-prep pattern (BigQuery -> GCS -> basic quality gate).

Component function bodies are intentionally self-contained (all imports are
local to the function): the KFP SDK compiles a component by serializing only
the function's own source, so it cannot reference names defined elsewhere in
this module -- only names imported or defined inside the function body itself
are available when it executes inside its container.
"""

import math
from collections.abc import Callable
from typing import Any, cast

# NOTE: This module intentionally does NOT use `from __future__ import
# annotations`. KFP v2's lightweight-component introspection
# (`dsl.component`) inspects function annotations as live type objects
# (e.g. to detect `dsl.Output[dsl.Dataset]`); PEP 563 postponed evaluation
# would turn those into plain strings and break component compilation with
# "Artifacts must have both a schema_title and a schema_version". Python
# 3.10+'s native `list[...]`/`X | None` syntax (used below) does not require
# the future import anyway.
from kfp import dsl
from kfp.dsl import PipelineTask

from sfl_vertex_pipelines.utils.config_schemas import AcceleratorType, MachineConfig

#: Default container image for lightweight Python components built with
#: :func:`make_python_component`. Pin to an internally-mirrored image in
#: production to avoid depending on Docker Hub's public `python` tags.
DEFAULT_BASE_IMAGE = "python:3.11-slim"


def apply_resources(task: PipelineTask, machine_config: MachineConfig) -> PipelineTask:
    """Apply a :class:`MachineConfig` to a pipeline task's compute resources.

    Call this on the ``PipelineTask`` returned from invoking a component
    inside a ``@dsl.pipeline``-decorated function, e.g.::

        @dsl.pipeline
        def my_pipeline():
            task = train_component(...)
            apply_resources(task, MachineConfig(machine_type="n1-highmem-8", cpu_limit=8))

    Args:
        task: The ``PipelineTask`` to configure, as returned by calling a
            ``@dsl.component``-decorated function inside a pipeline.
        machine_config: Desired compute resources for this task.

    Returns:
        The same ``task``, for chaining.
    """
    task.set_cpu_limit(str(machine_config.cpu_limit))
    # KFP's memory-limit string must be an integer followed by a unit suffix
    # (its validation regex rejects "16.0G"); round a fractional GiB value up
    # so the task is never under-provisioned relative to the requested amount.
    memory_limit_gb = math.ceil(machine_config.memory_limit_gb)
    task.set_memory_limit(f"{memory_limit_gb}G")

    if machine_config.accelerator_type is not AcceleratorType.NONE:
        task.set_accelerator_type(machine_config.accelerator_type.value)
        task.set_accelerator_limit(machine_config.accelerator_count)

    return task


def make_python_component(
    func: Callable[..., Any],
    *,
    base_image: str = DEFAULT_BASE_IMAGE,
    packages_to_install: list[str] | None = None,
) -> Callable[..., PipelineTask]:
    """Wrap a plain Python function into a KFP v2 lightweight component.

    Standardizes component creation so data scientists don't need to learn
    ``@dsl.component`` syntax directly: they write a normal, type-hinted
    Python function (using KFP's ``Input``/``Output`` artifact annotations
    where needed) and this factory applies the project's default base image
    and dependency-install conventions.

    Args:
        func: A function whose body is self-contained (only uses names
            imported within the function itself, per KFP lightweight
            component constraints).
        base_image: Container image the component runs in. Defaults to
            :data:`DEFAULT_BASE_IMAGE`.
        packages_to_install: Extra pip packages installed into the container
            before the function runs.

    Returns:
        A callable KFP component usable inside a ``@dsl.pipeline`` function.
    """
    return cast(
        Callable[..., PipelineTask],
        dsl.component(
            func,
            base_image=base_image,
            packages_to_install=packages_to_install or [],
        ),
    )


@dsl.component(  # type: ignore[untyped-decorator]
    base_image=DEFAULT_BASE_IMAGE,
    packages_to_install=[
        "google-cloud-bigquery[pandas]>=3.20.0",
        "google-cloud-bigquery-storage>=2.24.0",
        "pandas>=2.0.0",
        "pyarrow>=15.0.0",
    ],
)
def extract_bigquery_table(
    project: str,
    table_id: str,
    output_dataset: dsl.Output[dsl.Dataset],
) -> None:
    """Export a BigQuery table to GCS as Parquet, tracked as a pipeline Dataset artifact.

    Args:
        project: GCP project ID to bill the extract job to.
        table_id: Fully-qualified source table: ``"project.dataset.table"``.
        output_dataset: KFP-managed output artifact; its ``.path`` is the
            GCS URI the table is exported to (``.parquet`` is appended).
    """
    from google.cloud import bigquery

    destination_uri = f"{output_dataset.path}.parquet"
    client = bigquery.Client(project=project)
    table_ref = bigquery.TableReference.from_string(table_id, default_project=project)
    job_config = bigquery.ExtractJobConfig(  # type: ignore[no-untyped-call]
        destination_format=bigquery.DestinationFormat.PARQUET
    )
    extract_job = client.extract_table(table_ref, destination_uri, job_config=job_config)
    extract_job.result()

    output_dataset.metadata["source_table"] = table_id
    output_dataset.metadata["format"] = "parquet"
    output_dataset.uri = destination_uri


@dsl.component(  # type: ignore[untyped-decorator]
    base_image=DEFAULT_BASE_IMAGE,
    packages_to_install=["pandas>=2.0.0", "pyarrow>=15.0.0", "google-cloud-storage>=2.16.0"],
)
def validate_dataset(
    input_dataset: dsl.Input[dsl.Dataset],
    max_null_fraction: float,
    min_row_count: int,
    validation_metrics: dsl.Output[dsl.Metrics],
) -> None:
    """Gate a pipeline on basic data-quality checks before training proceeds.

    Fails the component (raising ``ValueError``, which KFP surfaces as a
    failed task and halts downstream steps) if the input dataset is smaller
    than ``min_row_count`` rows or any column exceeds ``max_null_fraction``
    missing values.

    Args:
        input_dataset: A Parquet dataset artifact, e.g. produced by
            :func:`extract_bigquery_table`.
        max_null_fraction: Maximum allowed fraction of nulls in any single column.
        min_row_count: Minimum number of rows required to pass validation.
        validation_metrics: KFP-managed output artifact that validation
            metrics (row count, max null fraction observed) are logged to.

    Raises:
        ValueError: If the dataset fails either quality check.
    """
    import pandas as pd

    source_path = (
        input_dataset.uri if input_dataset.uri.endswith(".parquet") else input_dataset.path
    )
    df = pd.read_parquet(source_path)

    row_count = len(df)
    null_fractions = df.isna().mean()
    observed_max_null_fraction = float(null_fractions.max()) if not df.empty else 0.0

    validation_metrics.log_metric("row_count", row_count)
    validation_metrics.log_metric("max_null_fraction", observed_max_null_fraction)

    if row_count < min_row_count:
        raise ValueError(f"Dataset has {row_count} rows, below required minimum {min_row_count}")
    if observed_max_null_fraction > max_null_fraction:
        worst_column = str(null_fractions.idxmax())
        raise ValueError(
            f"Column '{worst_column}' has {observed_max_null_fraction:.2%} nulls, "
            f"exceeding max_null_fraction={max_null_fraction:.2%}"
        )
