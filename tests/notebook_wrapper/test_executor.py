"""Tests for local notebook execution helpers."""

from __future__ import annotations

from pathlib import Path

import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_notebook

from sfl_vertex_pipelines.notebook_wrapper import executor


def _write_parameterized_notebook(path: Path) -> None:
    """Write a minimal notebook with a `parameters`-tagged cell and a scrapbook glue call."""
    params_cell = new_code_cell("learning_rate = 0.1\nn_estimators = 50")
    params_cell["metadata"]["tags"] = ["parameters"]

    body_cell = new_code_cell(
        "import scrapbook as sb\n"
        "accuracy = n_estimators * learning_rate\n"
        "sb.glue('accuracy', accuracy)\n"
    )

    notebook = new_notebook(
        cells=[params_cell, body_cell],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    nbformat.write(notebook, str(path))


@pytest.fixture
def parameterized_notebook(tmp_path: Path) -> Path:
    notebook_path = tmp_path / "input.ipynb"
    _write_parameterized_notebook(notebook_path)
    return notebook_path


class TestExecuteNotebook:
    def test_executes_and_injects_parameters(
        self, tmp_path: Path, parameterized_notebook: Path
    ) -> None:
        output_path = tmp_path / "output.ipynb"

        result = executor.execute_notebook(
            parameterized_notebook,
            output_path,
            parameters={"learning_rate": 0.5, "n_estimators": 10},
            progress_bar=False,
        )

        assert result == output_path
        assert output_path.exists()
        scraps = executor.extract_output_parameters(output_path)
        assert scraps["accuracy"] == pytest.approx(5.0)


class TestConvertNotebookToHtml:
    def test_renders_html(self, tmp_path: Path, parameterized_notebook: Path) -> None:
        output_path = tmp_path / "output.ipynb"
        executor.execute_notebook(parameterized_notebook, output_path, {}, progress_bar=False)

        html_path = executor.convert_notebook_to_html(output_path)

        assert html_path == output_path.with_suffix(".html")
        assert "<html" in html_path.read_text(encoding="utf-8").lower()

    def test_custom_html_path(self, tmp_path: Path, parameterized_notebook: Path) -> None:
        output_path = tmp_path / "output.ipynb"
        executor.execute_notebook(parameterized_notebook, output_path, {}, progress_bar=False)
        custom_html = tmp_path / "report.html"

        result = executor.convert_notebook_to_html(output_path, custom_html)

        assert result == custom_html
        assert custom_html.exists()


class TestValidateHasParametersCell:
    def test_true_when_tagged(self, parameterized_notebook: Path) -> None:
        assert executor.validate_has_parameters_cell(parameterized_notebook) is True

    def test_false_when_untagged(self, tmp_path: Path) -> None:
        notebook = new_notebook(cells=[new_code_cell("x = 1")])
        path = tmp_path / "untagged.ipynb"
        nbformat.write(notebook, str(path))
        assert executor.validate_has_parameters_cell(path) is False
