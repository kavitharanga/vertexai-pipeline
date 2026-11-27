"""Tests for the notebook-to-component factory.

Deliberately does NOT use `from __future__ import annotations`: this mirrors
the constraint that applies to the component module under test.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_notebook
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.notebook_wrapper.component_factory import (
    DEFAULT_NOTEBOOK_BASE_IMAGE,
    _execute_notebook_impl,
    create_notebook_component,
)


def _write_notebook(path: Path) -> None:
    params_cell = new_code_cell("learning_rate = 0.1")
    params_cell["metadata"]["tags"] = ["parameters"]
    body_cell = new_code_cell("import scrapbook as sb\nsb.glue('score', learning_rate * 10)\n")
    notebook = new_notebook(
        cells=[params_cell, body_cell],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    nbformat.write(notebook, str(path))


class TestCreateNotebookComponent:
    def test_builds_component_with_custom_name(self) -> None:
        component = create_notebook_component("my-notebook-step")
        assert component.component_spec.name == "my-notebook-step"

    def test_uses_default_base_image(self) -> None:
        component = create_notebook_component("step")
        assert (
            component.component_spec.implementation.container.image == DEFAULT_NOTEBOOK_BASE_IMAGE
        )

    def test_merges_extra_packages(self) -> None:
        component = create_notebook_component("step", packages_to_install=["scikit-learn==1.5.0"])
        command_text = " ".join(component.component_spec.implementation.container.command)
        assert "scikit-learn==1.5.0" in command_text
        assert "papermill" in command_text


class TestExecuteNotebookImpl:
    """Exercises the component's underlying implementation function directly."""

    def test_downloads_executes_and_publishes_outputs(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        source_notebook = tmp_path / "source.ipynb"
        _write_notebook(source_notebook)

        def fake_download_to_filename(self: object, filename: str) -> None:
            Path(filename).write_bytes(source_notebook.read_bytes())

        mock_blob = MagicMock()
        mock_blob.download_to_filename.side_effect = lambda filename: fake_download_to_filename(
            None, filename
        )
        mock_bucket = MagicMock()
        mock_bucket.blob.return_value = mock_blob
        mock_client = MagicMock()
        mock_client.bucket.return_value = mock_bucket
        mocker.patch("google.cloud.storage.Client", return_value=mock_client)

        executed_notebook = MagicMock()
        executed_notebook.path = str(tmp_path / "executed.ipynb")
        executed_notebook.metadata = {}
        html_report = MagicMock()
        html_report.path = str(tmp_path / "report.html")
        output_parameters = MagicMock()

        _execute_notebook_impl(
            notebook_gcs_uri="gs://my-bucket/notebooks/train.ipynb",
            parameters_json=json.dumps({"learning_rate": 0.2}),
            kernel_name="python3",
            executed_notebook=executed_notebook,
            html_report=html_report,
            output_parameters=output_parameters,
        )

        mock_bucket.blob.assert_called_once_with("notebooks/train.ipynb")
        assert Path(executed_notebook.path).exists()
        assert Path(html_report.path).exists()
        assert (
            executed_notebook.metadata["source_notebook"] == "gs://my-bucket/notebooks/train.ipynb"
        )
        output_parameters.log_metric.assert_called_once_with("score", pytest.approx(2.0))

    def test_rejects_non_gcs_uri(self) -> None:
        with pytest.raises(ValueError, match="must be a gs:// URI"):
            _execute_notebook_impl(
                notebook_gcs_uri="s3://wrong/scheme.ipynb",
                parameters_json="{}",
                kernel_name="python3",
                executed_notebook=MagicMock(),
                html_report=MagicMock(),
                output_parameters=MagicMock(),
            )
