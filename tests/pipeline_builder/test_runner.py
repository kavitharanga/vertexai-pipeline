"""Tests for the pipeline_builder.runner module (compile/submit/PipelineRunner).

Deliberately does NOT use `from __future__ import annotations`: `@dsl.pipeline`
needs live type annotations on the decorated function, for the same reason
`dsl.component` does (see the note in pipeline_builder/components.py).
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from kfp import dsl
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.pipeline_builder.exceptions import (
    PipelineCompilationError,
    PipelineSubmissionError,
)
from sfl_vertex_pipelines.pipeline_builder.runner import (
    PipelineRunner,
    compile_pipeline,
    load_pipeline_func,
    submit_pipeline,
)
from sfl_vertex_pipelines.utils.config_schemas import PipelineConfig


@dsl.component(base_image="python:3.11-slim")
def _noop_component(message: str) -> None:
    """A no-op lightweight component, just to give the dummy pipeline a task."""
    print(message)


@dsl.pipeline(name="dummy-pipeline")
def _dummy_pipeline(message: str = "hello") -> None:
    """A trivial single-task pipeline, for compile/submit tests."""
    _noop_component(message=message)


class TestCompilePipeline:
    def test_compiles_to_default_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        path = compile_pipeline(_dummy_pipeline, "dummy-pipeline")
        assert path == Path("dummy-pipeline.yaml")
        assert path.exists()

    def test_compiles_to_explicit_path(self, tmp_path: Path) -> None:
        output_path = tmp_path / "custom.yaml"
        path = compile_pipeline(_dummy_pipeline, "dummy-pipeline", output_path)
        assert path == output_path
        assert output_path.exists()

    def test_wraps_compilation_failures(self, tmp_path: Path) -> None:
        def not_a_pipeline() -> None:
            pass

        with pytest.raises(PipelineCompilationError, match="Failed to compile pipeline"):
            compile_pipeline(not_a_pipeline, "broken", tmp_path / "broken.yaml")


class TestSubmitPipeline:
    def test_submits_and_returns_job(
        self, tmp_path: Path, pipeline_config: PipelineConfig, mocker: MockerFixture
    ) -> None:
        package_path = compile_pipeline(_dummy_pipeline, "dummy-pipeline", tmp_path / "p.yaml")
        mock_job = MagicMock()
        mock_job.resource_name = "projects/p/locations/l/pipelineJobs/123"
        job_cls = mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")

        result = submit_pipeline(package_path, pipeline_config, parameter_values={"message": "hi"})

        job_cls.assert_called_once()
        mock_job.submit.assert_called_once()
        mock_job.wait.assert_not_called()
        assert result is mock_job

    def test_sync_waits_for_completion(
        self, tmp_path: Path, pipeline_config: PipelineConfig, mocker: MockerFixture
    ) -> None:
        package_path = compile_pipeline(_dummy_pipeline, "dummy-pipeline", tmp_path / "p.yaml")
        mock_job = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")

        submit_pipeline(package_path, pipeline_config, sync=True)

        mock_job.wait.assert_called_once()

    def test_wraps_submission_failures(
        self, tmp_path: Path, pipeline_config: PipelineConfig, mocker: MockerFixture
    ) -> None:
        package_path = compile_pipeline(_dummy_pipeline, "dummy-pipeline", tmp_path / "p.yaml")
        mock_job = MagicMock()
        mock_job.submit.side_effect = RuntimeError("quota exceeded")
        mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")

        with pytest.raises(PipelineSubmissionError, match="Failed to submit pipeline"):
            submit_pipeline(package_path, pipeline_config)


class TestLoadPipelineFunc:
    def test_loads_attribute_from_module(self) -> None:
        func = load_pipeline_func("tests.pipeline_builder.test_runner:_dummy_pipeline")
        assert func is _dummy_pipeline

    def test_rejects_malformed_reference(self) -> None:
        with pytest.raises(ValueError, match=r"must be in 'module\.path:attribute' form"):
            load_pipeline_func("not-a-valid-reference")

    def test_raises_for_missing_module(self) -> None:
        with pytest.raises(ImportError):
            load_pipeline_func("this.module.does.not.exist:anything")


class TestPipelineRunner:
    def test_compile_then_submit_reuses_compiled_path(
        self, tmp_path: Path, pipeline_config: PipelineConfig, mocker: MockerFixture
    ) -> None:
        runner = PipelineRunner(_dummy_pipeline, pipeline_config)
        compiled_path = runner.compile(tmp_path / "p.yaml")

        mock_job = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")

        runner.submit()

        assert compiled_path.exists()
        mock_job.submit.assert_called_once()

    def test_run_is_synchronous(
        self,
        tmp_path: Path,
        pipeline_config: PipelineConfig,
        mocker: MockerFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)  # compile() with no output_path defaults to cwd
        runner = PipelineRunner(_dummy_pipeline, pipeline_config)
        mock_job = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")

        runner.run()

        mock_job.wait.assert_called_once()
