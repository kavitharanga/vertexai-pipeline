"""Tests for BigQuery utility helpers."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest
from google.api_core.exceptions import NotFound
from google.cloud import bigquery
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.utils import bigquery as bq_utils


@pytest.fixture
def mock_client(mocker: MockerFixture) -> MagicMock:
    """Patch bq_utils._client to return a MagicMock BigQuery client."""
    client = MagicMock()
    client.project = "default-project"
    mocker.patch.object(bq_utils, "_client", return_value=client)
    return client


class TestRunQuery:
    def test_returns_dataframe(
        self, mock_client: MagicMock, sample_dataframe: pd.DataFrame
    ) -> None:
        query_job = MagicMock()
        query_job.result.return_value.to_dataframe.return_value = sample_dataframe
        mock_client.query.return_value = query_job

        result = bq_utils.run_query("SELECT * FROM `p.d.t`")

        pd.testing.assert_frame_equal(result, sample_dataframe)
        mock_client.query.assert_called_once()

    def test_passes_query_parameters(
        self, mock_client: MagicMock, sample_dataframe: pd.DataFrame
    ) -> None:
        query_job = MagicMock()
        query_job.result.return_value.to_dataframe.return_value = sample_dataframe
        mock_client.query.return_value = query_job
        param = bigquery.ScalarQueryParameter("region", "STRING", "us")

        bq_utils.run_query("SELECT 1", query_parameters=[param])

        _, kwargs = mock_client.query.call_args
        assert kwargs["job_config"].query_parameters == [param]


class TestTableExists:
    def test_true_when_present(self, mock_client: MagicMock) -> None:
        mock_client.get_table.return_value = MagicMock()
        assert bq_utils.table_exists("p.d.t") is True

    def test_false_when_not_found(self, mock_client: MagicMock) -> None:
        mock_client.get_table.side_effect = NotFound("missing")
        assert bq_utils.table_exists("p.d.t") is False


class TestCreateDatasetIfNotExists:
    def test_returns_existing_dataset(self, mock_client: MagicMock) -> None:
        existing = MagicMock()
        mock_client.get_dataset.return_value = existing
        result = bq_utils.create_dataset_if_not_exists("p.my_dataset")
        assert result is existing
        mock_client.create_dataset.assert_not_called()

    def test_creates_when_missing(self, mock_client: MagicMock) -> None:
        mock_client.get_dataset.side_effect = NotFound("missing")
        created = MagicMock()
        mock_client.create_dataset.return_value = created

        result = bq_utils.create_dataset_if_not_exists("p.my_dataset", location="EU")

        assert result is created
        mock_client.create_dataset.assert_called_once()


class TestLoadDataframeToTable:
    def test_loads_and_returns_table_reference(
        self, mock_client: MagicMock, sample_dataframe: pd.DataFrame
    ) -> None:
        load_job = MagicMock()
        mock_client.load_table_from_dataframe.return_value = load_job
        table = MagicMock()
        table.num_rows = 3
        table.reference = "p.d.t"
        mock_client.get_table.return_value = table

        result = bq_utils.load_dataframe_to_table(sample_dataframe, "p.d.t")

        load_job.result.assert_called_once()
        assert result == "p.d.t"


class TestExtractTableToGcs:
    def test_extracts_and_returns_destination(self, mock_client: MagicMock) -> None:
        extract_job = MagicMock()
        mock_client.extract_table.return_value = extract_job

        result = bq_utils.extract_table_to_gcs("p.d.t", "gs://b/export-*.parquet")

        extract_job.result.assert_called_once()
        assert result == "gs://b/export-*.parquet"
