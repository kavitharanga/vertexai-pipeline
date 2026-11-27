"""Tests for Vertex AI Experiment / Metadata tracking helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.utils import metadata


class TestInitExperiment:
    def test_initializes_aiplatform_sdk(self, mocker: MockerFixture) -> None:
        init_mock = mocker.patch("sfl_vertex_pipelines.utils.metadata.aiplatform.init")

        metadata.init_experiment(
            "churn-model",
            project="my-project",
            location="us-central1",
            staging_bucket="gs://my-bucket",
        )

        init_mock.assert_called_once_with(
            project="my-project",
            location="us-central1",
            experiment="churn-model",
            staging_bucket="gs://my-bucket",
        )


class TestStartRun:
    def test_ends_run_on_normal_exit(self, mocker: MockerFixture) -> None:
        mock_run = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.utils.metadata.aiplatform.start_run", return_value=mock_run
        )

        with metadata.start_run("train-001") as run:
            assert run is mock_run
            mock_run.end_run.assert_not_called()

        mock_run.end_run.assert_called_once()

    def test_ends_run_on_exception(self, mocker: MockerFixture) -> None:
        mock_run = MagicMock()
        mocker.patch(
            "sfl_vertex_pipelines.utils.metadata.aiplatform.start_run", return_value=mock_run
        )

        with pytest.raises(ValueError), metadata.start_run("train-002"):
            raise ValueError("boom")

        mock_run.end_run.assert_called_once()

    def test_passes_resume_flag(self, mocker: MockerFixture) -> None:
        start_run_mock = mocker.patch(
            "sfl_vertex_pipelines.utils.metadata.aiplatform.start_run", return_value=MagicMock()
        )

        with metadata.start_run("train-003", resume=True):
            pass

        start_run_mock.assert_called_once_with(run="train-003", resume=True)


class TestLogParamsAndMetrics:
    def test_log_params_delegates_to_run(self) -> None:
        run = MagicMock(name="train-004")
        metadata.log_params(run, {"learning_rate": 0.01})
        run.log_params.assert_called_once_with({"learning_rate": 0.01})

    def test_log_metrics_delegates_to_run(self) -> None:
        run = MagicMock(name="train-005")
        metadata.log_metrics(run, {"auc": 0.91})
        run.log_metrics.assert_called_once_with({"auc": 0.91})


class TestLogPipelineJobToExperiment:
    def test_associates_pipeline_job(self, mocker: MockerFixture) -> None:
        log_mock = mocker.patch("sfl_vertex_pipelines.utils.metadata.aiplatform.log")
        pipeline_job = MagicMock()
        pipeline_job.resource_name = "projects/p/locations/l/pipelineJobs/123"

        metadata.log_pipeline_job_to_experiment(pipeline_job)

        log_mock.assert_called_once_with(pipeline_job=pipeline_job)
