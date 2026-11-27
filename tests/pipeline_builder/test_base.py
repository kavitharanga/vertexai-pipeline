"""Tests for pipeline_builder.base.BasePipeline.

Deliberately does NOT use `from __future__ import annotations`: the nested
`@dsl.pipeline`-decorated function returned by `define()` below needs live
type annotations (see the note in pipeline_builder/components.py).
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from kfp import dsl
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.pipeline_builder.base import BasePipeline
from sfl_vertex_pipelines.pipeline_builder.exceptions import PipelineCompilationError
from sfl_vertex_pipelines.utils.config_schemas import PipelineConfig


@dsl.component(base_image="python:3.11-slim")
def _greet_component(name: str) -> None:
    """A no-op lightweight component used to give test pipelines a task."""
    print(f"hello {name}")


class _GreetingPipeline(BasePipeline):
    """A minimal concrete BasePipeline subclass for tests."""

    def define(self):
        @dsl.pipeline(name=self.config.pipeline_name)
        def pipeline(name: str = "world") -> None:
            _greet_component(name=name)

        return pipeline


class _BrokenPipeline(BasePipeline):
    """A BasePipeline subclass whose define() does not return a valid pipeline function."""

    def define(self):
        def not_a_pipeline() -> None:
            pass

        return not_a_pipeline


class TestBasePipelineCompile:
    def test_compile_writes_package(self, tmp_path: Path, pipeline_config: PipelineConfig) -> None:
        pipeline = _GreetingPipeline(pipeline_config)
        output_path = tmp_path / "greeting.yaml"

        result = pipeline.compile(output_path)

        assert result == output_path
        assert output_path.exists()
        assert pipeline._compiled_path == output_path

    def test_compile_failure_raises_pipeline_compilation_error(
        self, tmp_path: Path, pipeline_config: PipelineConfig
    ) -> None:
        pipeline = _BrokenPipeline(pipeline_config)
        with pytest.raises(PipelineCompilationError):
            pipeline.compile(tmp_path / "broken.yaml")


class TestBasePipelineSubmit:
    def test_submit_compiles_if_needed_and_submits(
        self,
        tmp_path: Path,
        pipeline_config: PipelineConfig,
        mocker: MockerFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)  # compile() with no output_path defaults to cwd
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")
        mock_job = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        pipeline = _GreetingPipeline(pipeline_config)

        job = pipeline.submit(parameter_values={"name": "data science"})

        assert job is mock_job
        mock_job.submit.assert_called_once()

    def test_submit_reuses_prior_compile(
        self, tmp_path: Path, pipeline_config: PipelineConfig, mocker: MockerFixture
    ) -> None:
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")
        mock_job = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        pipeline = _GreetingPipeline(pipeline_config)
        compiled_path = pipeline.compile(tmp_path / "greeting.yaml")

        define_spy = mocker.spy(pipeline, "define")
        pipeline.submit()

        define_spy.assert_not_called()
        assert pipeline._compiled_path == compiled_path

    def test_run_blocks_until_complete(
        self,
        tmp_path: Path,
        pipeline_config: PipelineConfig,
        mocker: MockerFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)  # compile() with no output_path defaults to cwd
        mocker.patch("sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.init")
        mock_job = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.pipeline_builder.runner.aiplatform.PipelineJob",
            return_value=mock_job,
        )
        pipeline = _GreetingPipeline(pipeline_config)

        pipeline.run()

        mock_job.wait.assert_called_once()
