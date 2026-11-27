"""Tests for the sfl-pipeline CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import nbformat
import pytest
from click.testing import CliRunner
from nbformat.v4 import new_code_cell, new_notebook
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.notebook_wrapper.cli import cli


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def sample_notebook(tmp_path: Path) -> Path:
    cell = new_code_cell("x = 1")
    cell["metadata"]["tags"] = ["parameters"]
    notebook = new_notebook(
        cells=[cell],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    )
    path = tmp_path / "notebook.ipynb"
    nbformat.write(notebook, str(path))
    return path


class TestWrapNotebook:
    def test_uploads_and_scaffolds(
        self, runner: CliRunner, sample_notebook: Path, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        upload_mock = mocker.patch("sfl_vertex_pipelines.notebook_wrapper.cli.upload_file")
        output_path = tmp_path / "stub.py"

        result = runner.invoke(
            cli,
            [
                "wrap-notebook",
                str(sample_notebook),
                "--gcs-destination",
                "gs://bucket/notebooks/train.ipynb",
                "--component-name",
                "train-model",
                "--output",
                str(output_path),
            ],
        )

        assert result.exit_code == 0, result.output
        upload_mock.assert_called_once_with(
            str(sample_notebook), "gs://bucket/notebooks/train.ipynb"
        )
        assert output_path.exists()
        stub_contents = output_path.read_text(encoding="utf-8")
        assert "train_model_component" in stub_contents
        assert "gs://bucket/notebooks/train.ipynb" in stub_contents


class TestRunNotebook:
    def test_executes_locally_and_reports_outputs(
        self, runner: CliRunner, sample_notebook: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.executor.execute_notebook",
            return_value=sample_notebook,
        )
        mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.executor.convert_notebook_to_html",
            return_value=Path("report.html"),
        )
        mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.executor.extract_output_parameters",
            return_value={"score": 0.9},
        )

        result = runner.invoke(cli, ["run-notebook", str(sample_notebook)])

        assert result.exit_code == 0, result.output
        assert "Executed notebook written to" in result.output
        assert "HTML report written to" in result.output
        assert "score" in result.output

    def test_reports_execution_failure(
        self, runner: CliRunner, sample_notebook: Path, mocker: MockerFixture
    ) -> None:
        mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.executor.execute_notebook",
            side_effect=RuntimeError("cell failed"),
        )

        result = runner.invoke(cli, ["run-notebook", str(sample_notebook)])

        assert result.exit_code == 1
        assert "Notebook execution failed" in result.output


class TestCompileCmd:
    def test_compiles_loaded_pipeline(self, runner: CliRunner, mocker: MockerFixture) -> None:
        pipeline_func = object()
        mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.load_pipeline_func",
            return_value=pipeline_func,
        )
        compile_mock = mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.compile_pipeline",
            return_value=Path("out.yaml"),
        )

        result = runner.invoke(
            cli,
            [
                "compile",
                "--pipeline",
                "my_pkg.pipelines:pipeline",
                "--pipeline-name",
                "my-pipeline",
            ],
        )

        assert result.exit_code == 0, result.output
        compile_mock.assert_called_once_with(pipeline_func, "my-pipeline", None)


class TestSubmitCmd:
    def test_submits_with_parsed_params(
        self, runner: CliRunner, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        package_path = tmp_path / "package.yaml"
        package_path.write_text("fake", encoding="utf-8")
        params_path = tmp_path / "params.json"
        params_path.write_text(json.dumps({"table_id": "p.d.t"}), encoding="utf-8")

        mock_job = MagicMock()
        mock_job.resource_name = "projects/p/locations/l/pipelineJobs/123"
        submit_mock = mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.submit_pipeline", return_value=mock_job
        )

        result = runner.invoke(
            cli,
            [
                "submit",
                "--package",
                str(package_path),
                "--project",
                "my-project",
                "--pipeline-root",
                "gs://bucket/root",
                "--pipeline-name",
                "my-pipeline",
                "--params",
                str(params_path),
            ],
        )

        assert result.exit_code == 0, result.output
        assert "Submitted PipelineJob" in result.output
        _, kwargs = submit_mock.call_args
        assert kwargs["parameter_values"] == {"table_id": "p.d.t"}
