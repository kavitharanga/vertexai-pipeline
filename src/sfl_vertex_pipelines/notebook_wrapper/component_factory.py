"""Turn a GCS-hosted Jupyter notebook into a KFP v2 pipeline component.

This is the core notebook-to-pipeline "bridge": a data scientist's notebook
is uploaded to GCS once (see
:func:`sfl_vertex_pipelines.notebook_wrapper.cli.cli`'s ``wrap`` command),
and :func:`create_notebook_component` wraps a self-contained Papermill
executor function into a ``dsl.component`` that downloads, parameterizes,
executes, and publishes that notebook as a normal pipeline step -- no KFP
knowledge or component boilerplate required from the notebook's author.

The notebook's GCS location and runtime parameters are ordinary **component
inputs** (passed at pipeline-call time), not values baked into the function
via closures: KFP lightweight components compile by serializing a
component's own source (``inspect.getsource``) and re-executing it inside an
isolated container namespace, so a closure over an outer-scope variable would
raise ``NameError`` at runtime. Only ``base_image`` and
``packages_to_install`` -- which configure the *container*, not the function
body -- vary per call to :func:`create_notebook_component`.
"""

from collections.abc import Callable
from typing import cast

from kfp import dsl
from kfp.dsl import PipelineTask

# NOTE: This module intentionally does NOT use `from __future__ import
# annotations` -- see the matching note in pipeline_builder/components.py;
# `_execute_notebook_impl`'s dsl.Output[...] annotations must remain live
# type objects for KFP's component compiler to introspect correctly.

#: Default container image for notebook-execution components. Must provide a
#: Jupyter kernel; pin to an internally-mirrored image with your team's data
#: science dependencies pre-installed in production to avoid a slow pip
#: install of heavy packages (pandas, scikit-learn, etc.) on every run.
DEFAULT_NOTEBOOK_BASE_IMAGE = "python:3.11-slim"

#: Packages required to execute and report on a notebook inside the component
#: container. Merged with any extra packages the notebook itself needs
#: (e.g. ``scikit-learn``, ``xgboost``) via ``packages_to_install``.
_REQUIRED_PACKAGES = (
    "papermill>=2.5.0",
    "nbconvert>=7.16.0",
    "nbformat>=5.10.0",
    "scrapbook>=0.5.0",
    "google-cloud-storage>=2.16.0",
    "ipykernel>=6.29.0",
)


def _execute_notebook_impl(
    notebook_gcs_uri: str,
    parameters_json: str,
    kernel_name: str,
    executed_notebook: dsl.Output[dsl.Artifact],
    html_report: dsl.Output[dsl.HTML],
    output_parameters: dsl.Output[dsl.Metrics],
) -> None:
    """Download, parameterize, execute, and publish a notebook (runs inside the container).

    Args:
        notebook_gcs_uri: ``gs://`` URI of the source ``.ipynb`` to execute.
        parameters_json: JSON-encoded object injected into the notebook's
            ``parameters``-tagged cell via Papermill.
        kernel_name: Jupyter kernel to execute the notebook with.
        executed_notebook: KFP-managed output artifact: the fully executed
            ``.ipynb``, with outputs from every cell.
        html_report: KFP-managed output artifact: a static HTML rendering of
            the executed notebook, for human review in the Vertex AI console.
        output_parameters: KFP-managed output artifact: numeric values the
            notebook recorded via ``scrapbook.glue(name, value)``, surfaced
            as pipeline metrics so downstream steps (or the console) can read
            them without opening the notebook.
    """
    import json
    import shutil
    import tempfile
    from pathlib import Path

    import nbformat
    import papermill as pm
    import scrapbook as sb
    from google.cloud import storage
    from nbconvert import HTMLExporter

    if not notebook_gcs_uri.startswith("gs://"):
        raise ValueError(f"notebook_gcs_uri must be a gs:// URI, got '{notebook_gcs_uri}'")
    bucket_name, _, blob_name = notebook_gcs_uri[len("gs://") :].partition("/")
    if not blob_name:
        raise ValueError(f"notebook_gcs_uri '{notebook_gcs_uri}' is missing an object path")

    work_dir = Path(tempfile.mkdtemp())
    local_input_path = work_dir / "input.ipynb"
    local_output_path = work_dir / "output.ipynb"

    storage_client = storage.Client()
    storage_client.bucket(bucket_name).blob(blob_name).download_to_filename(str(local_input_path))

    parameters = json.loads(parameters_json) if parameters_json else {}
    pm.execute_notebook(
        input_path=str(local_input_path),
        output_path=str(local_output_path),
        parameters=parameters,
        kernel_name=kernel_name,
        progress_bar=False,
        request_save_on_cell_execute=True,
    )

    shutil.copyfile(local_output_path, executed_notebook.path)
    executed_notebook.metadata["source_notebook"] = notebook_gcs_uri

    notebook_node = nbformat.read(str(local_output_path), as_version=4)  # type: ignore[no-untyped-call]
    html_body, _resources = HTMLExporter().from_notebook_node(  # type: ignore[no-untyped-call]
        notebook_node
    )
    Path(html_report.path).write_text(html_body, encoding="utf-8")

    scraps = sb.read_notebook(str(local_output_path)).scraps.data_dict
    for key, value in scraps.items():
        if isinstance(value, (int, float)):
            output_parameters.log_metric(key, float(value))


def create_notebook_component(
    component_name: str,
    *,
    base_image: str = DEFAULT_NOTEBOOK_BASE_IMAGE,
    packages_to_install: list[str] | None = None,
) -> Callable[..., PipelineTask]:
    """Build a KFP v2 component that executes a GCS-hosted notebook as a pipeline step.

    The returned component takes three inputs when called inside a
    ``@dsl.pipeline`` function: ``notebook_gcs_uri`` (``str``),
    ``parameters_json`` (``str``, JSON-encoded Papermill parameters), and
    ``kernel_name`` (``str``, defaults should be supplied at call time, e.g.
    ``"python3"``). It produces three outputs: ``executed_notebook``
    (the run ``.ipynb``), ``html_report`` (a static HTML rendering), and
    ``output_parameters`` (numeric values the notebook recorded via
    ``scrapbook.glue``, logged as pipeline metrics).

    Args:
        component_name: Display name for the component in the Vertex AI console.
        base_image: Container image to execute the notebook in. Must include
            a Jupyter kernel matching ``kernel_name``, or install one via
            ``packages_to_install``. Defaults to :data:`DEFAULT_NOTEBOOK_BASE_IMAGE`.
        packages_to_install: Extra pip packages the notebook itself needs
            (e.g. ``["scikit-learn==1.5.0", "xgboost==2.1.0"]``), merged with
            the fixed set required to execute/report on the notebook.

    Returns:
        A callable KFP component usable inside a ``@dsl.pipeline`` function.

    Example:
        >>> train_step_component = create_notebook_component(
        ...     "train-churn-model",
        ...     packages_to_install=["scikit-learn==1.5.0", "pandas==2.2.0"],
        ... )
        >>> @dsl.pipeline(name="churn-training")
        ... def pipeline(notebook_uri: str) -> None:
        ...     train_step_component(
        ...         notebook_gcs_uri=notebook_uri,
        ...         parameters_json='{"learning_rate": 0.01, "n_estimators": 200}',
        ...         kernel_name="python3",
        ...     )
    """
    merged_packages = sorted(set(_REQUIRED_PACKAGES) | set(packages_to_install or []))
    component = dsl.component(
        _execute_notebook_impl,
        base_image=base_image,
        packages_to_install=merged_packages,
    )
    component.component_spec.name = component_name
    return cast(Callable[..., PipelineTask], component)
