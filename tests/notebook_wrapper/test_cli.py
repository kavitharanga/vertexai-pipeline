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


class TestInitBatchPipeline:
    def test_scaffolds_sequential_and_parallel_stages(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        result = runner.invoke(
            cli,
            [
                "init-batch-pipeline",
                "--stages",
                "preprocessing:sequential,inference:parallel:20,postprocessing:sequential",
                "--output-dir",
                str(tmp_path),
                "--pipeline-name",
                "churn-batch-inference",
            ],
        )

        assert result.exit_code == 0, result.output
        assert (tmp_path / "scripts" / "__init__.py").exists()
        assert (tmp_path / "scripts" / "preprocessing.py").exists()
        assert (tmp_path / "scripts" / "inference.py").exists()
        assert (tmp_path / "scripts" / "postprocessing.py").exists()
        assert (tmp_path / "main.py").exists()
        assert (tmp_path / "requirements.txt").exists()

        inference_stub = (tmp_path / "scripts" / "inference.py").read_text(encoding="utf-8")
        assert "def inference(input_uri: str, output_prefix: str) -> str:" in inference_stub
        assert "raise NotImplementedError" in inference_stub
        assert "from __future__ import annotations" not in inference_stub.splitlines()

        config_text = (tmp_path / "pipeline_config.yaml").read_text(encoding="utf-8")
        assert "TODO_SET_PROJECT_ID" in config_text
        assert "shard_count: 20" in config_text
        assert "churn-batch-inference" in config_text

    def test_rejects_malformed_stage_spec(self, runner: CliRunner, tmp_path: Path) -> None:
        result = runner.invoke(
            cli,
            ["init-batch-pipeline", "--stages", "bad_spec", "--output-dir", str(tmp_path)],
        )
        assert result.exit_code != 0

    def test_requires_shard_count_for_parallel(self, runner: CliRunner, tmp_path: Path) -> None:
        result = runner.invoke(
            cli,
            [
                "init-batch-pipeline",
                "--stages",
                "inference:parallel",
                "--output-dir",
                str(tmp_path),
            ],
        )
        assert result.exit_code != 0
        assert "shard_count" in result.output

    def test_generated_pipeline_config_loads_once_filled_in(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        runner.invoke(
            cli,
            [
                "init-batch-pipeline",
                "--stages",
                "preprocessing:sequential",
                "--output-dir",
                str(tmp_path),
            ],
        )
        config_path = tmp_path / "pipeline_config.yaml"
        filled_in = (
            config_path.read_text(encoding="utf-8")
            .replace("TODO_SET_PROJECT_ID", "my-test-project")
            .replace(
                "TODO_SET_PIPELINE_ROOT  # gs://your-bucket/pipeline-root",
                "gs://my-bucket/pipeline-root",
            )
            .replace("TODO_SET_INPUT_URI", "gs://my-bucket/raw-input")
        )
        filled_in = "\n".join(
            line for line in filled_in.splitlines() if "TODO_SET_SERVICE_ACCOUNT" not in line
        )
        config_path.write_text(filled_in, encoding="utf-8")

        from sfl_vertex_pipelines.pipeline_builder.staged_pipeline import load_batch_pipeline_config

        config = load_batch_pipeline_config(config_path)
        assert config.pipeline.project_id == "my-test-project"


class TestCompileCmd:
    def test_compiles_loaded_pipeline(self, runner: CliRunner, mocker: MockerFixture) -> None:
        pipeline_func = object()
        mocker.patch(
            "sfl_vertex_pipelines.notebook_wrapper.cli.load_callable",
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
