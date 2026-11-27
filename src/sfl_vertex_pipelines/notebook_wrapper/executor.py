"""Local notebook execution helpers, used for dry-running notebooks before wrapping them.

Mirrors the execution logic embedded in
:func:`sfl_vertex_pipelines.notebook_wrapper.component_factory._execute_notebook_impl`,
but operates on local files so a data scientist can validate parameterization
and catch failures (``pip install`` issues, bad parameter names, a cell that
raises) without a full pipeline submission round-trip.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import papermill as pm

from sfl_vertex_pipelines.utils.logging_utils import get_logger

logger = get_logger(__name__)


def execute_notebook(
    input_notebook_path: str | Path,
    output_notebook_path: str | Path,
    parameters: dict[str, Any] | None = None,
    *,
    kernel_name: str = "python3",
    progress_bar: bool = True,
) -> Path:
    """Execute a notebook locally with Papermill parameterization.

    Args:
        input_notebook_path: Path to the source ``.ipynb``.
        output_notebook_path: Path the executed notebook is written to.
        parameters: Values injected into the notebook's ``parameters``-tagged cell.
        kernel_name: Jupyter kernel to execute with.
        progress_bar: Whether Papermill prints a per-cell progress bar.

    Returns:
        ``output_notebook_path`` as a ``Path``, for chaining.

    Raises:
        papermill.exceptions.PapermillExecutionError: If a cell raises during execution.
    """
    input_path = Path(input_notebook_path)
    output_path = Path(output_notebook_path)
    logger.info(
        "Executing notebook %s -> %s with %d parameter(s)",
        input_path,
        output_path,
        len(parameters or {}),
    )
    pm.execute_notebook(
        input_path=str(input_path),
        output_path=str(output_path),
        parameters=parameters or {},
        kernel_name=kernel_name,
        progress_bar=progress_bar,
        request_save_on_cell_execute=True,
    )
    logger.info("Notebook execution complete: %s", output_path)
    return output_path


def convert_notebook_to_html(
    notebook_path: str | Path, html_path: str | Path | None = None
) -> Path:
    """Render a notebook to a static HTML report via nbconvert.

    Args:
        notebook_path: Path to a (typically already-executed) ``.ipynb`` file.
        html_path: Destination path. Defaults to ``notebook_path`` with a
            ``.html`` extension.

    Returns:
        The path the HTML report was written to.
    """
    import nbformat
    from nbconvert import HTMLExporter

    notebook_path = Path(notebook_path)
    resolved_html_path = Path(html_path) if html_path else notebook_path.with_suffix(".html")

    notebook_node = nbformat.read(str(notebook_path), as_version=4)  # type: ignore[no-untyped-call]
    body, _resources = HTMLExporter().from_notebook_node(notebook_node)  # type: ignore[no-untyped-call]
    resolved_html_path.write_text(body, encoding="utf-8")
    logger.info("Rendered HTML report: %s", resolved_html_path)
    return resolved_html_path


def extract_output_parameters(executed_notebook_path: str | Path) -> dict[str, Any]:
    """Extract scrapbook-recorded values from an executed notebook.

    Reads values the notebook recorded via ``scrapbook.glue(name, value)``,
    so a caller can validate a notebook's reported metrics locally before
    relying on them from inside a pipeline component.

    Args:
        executed_notebook_path: Path to a notebook that has already been
            executed via :func:`execute_notebook`.

    Returns:
        A mapping of recorded scrap names to their values. Empty if the
        notebook recorded no scraps.
    """
    import scrapbook as sb

    notebook = sb.read_notebook(str(executed_notebook_path))
    return dict(notebook.scraps.data_dict)


def validate_has_parameters_cell(notebook_path: str | Path) -> bool:
    """Check whether a notebook has a cell tagged ``parameters`` for Papermill injection.

    Args:
        notebook_path: Path to the ``.ipynb`` file to inspect.

    Returns:
        ``True`` if at least one cell is tagged ``"parameters"``.
    """
    import nbformat

    notebook_node = nbformat.read(str(notebook_path), as_version=4)  # type: ignore[no-untyped-call]
    return any(
        "parameters" in cell.get("metadata", {}).get("tags", []) for cell in notebook_node.cells
    )
