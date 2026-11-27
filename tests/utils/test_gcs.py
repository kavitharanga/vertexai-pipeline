"""Tests for GCS I/O helpers."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pandas as pd
import pytest
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.utils import gcs


@pytest.fixture
def mock_blob(mocker: MockerFixture) -> MagicMock:
    """Patch gcs.get_blob to return a MagicMock blob and return that mock."""
    blob = MagicMock()
    mocker.patch.object(gcs, "get_blob", return_value=blob)
    return blob


class TestSplitGcsUri:
    def test_valid_uri(self) -> None:
        bucket, blob_name = gcs._split_gcs_uri("gs://my-bucket/path/to/file.csv")
        assert bucket == "my-bucket"
        assert blob_name == "path/to/file.csv"

    def test_rejects_non_gs_scheme(self) -> None:
        with pytest.raises(gcs.GCSPathError):
            gcs._split_gcs_uri("s3://my-bucket/file.csv")

    def test_rejects_missing_object_path(self) -> None:
        with pytest.raises(gcs.GCSPathError):
            gcs._split_gcs_uri("gs://my-bucket")


class TestBlobHelpers:
    def test_blob_exists_true(self, mock_blob: MagicMock) -> None:
        mock_blob.exists.return_value = True
        assert gcs.blob_exists("gs://b/o.csv") is True

    def test_blob_exists_false(self, mock_blob: MagicMock) -> None:
        mock_blob.exists.return_value = False
        assert gcs.blob_exists("gs://b/o.csv") is False

    def test_list_blobs_sorted(self, mocker: MockerFixture) -> None:
        blob_a = MagicMock(name="a")
        blob_a.name = "prefix/b.csv"
        blob_b = MagicMock(name="b")
        blob_b.name = "prefix/a.csv"
        client = MagicMock()
        client.list_blobs.return_value = [blob_a, blob_b]
        mocker.patch.object(gcs, "_client", return_value=client)

        result = gcs.list_blobs("gs://my-bucket/prefix")

        assert result == ["gs://my-bucket/prefix/a.csv", "gs://my-bucket/prefix/b.csv"]
        client.list_blobs.assert_called_once_with("my-bucket", prefix="prefix")


class TestFileTransfer:
    def test_upload_file(self, mock_blob: MagicMock) -> None:
        result = gcs.upload_file("/tmp/local.csv", "gs://b/o.csv", content_type="text/csv")
        mock_blob.upload_from_filename.assert_called_once_with(
            "/tmp/local.csv", content_type="text/csv"
        )
        assert result == "gs://b/o.csv"

    def test_download_file(self, mock_blob: MagicMock) -> None:
        result = gcs.download_file("gs://b/o.csv", "/tmp/local.csv")
        mock_blob.download_to_filename.assert_called_once_with("/tmp/local.csv")
        assert result == "/tmp/local.csv"

    def test_upload_model_artifact_sets_octet_stream(self, mock_blob: MagicMock) -> None:
        gcs.upload_model_artifact("/tmp/model.pkl", "gs://b/model.pkl")
        mock_blob.upload_from_filename.assert_called_once_with(
            "/tmp/model.pkl", content_type="application/octet-stream"
        )


class TestDataFrameIO:
    def test_write_and_conceptually_read_csv(
        self, mock_blob: MagicMock, sample_dataframe: pd.DataFrame
    ) -> None:
        gcs.write_csv(sample_dataframe, "gs://b/data.csv")
        mock_blob.upload_from_string.assert_called_once()
        written_csv, kwargs = mock_blob.upload_from_string.call_args
        assert kwargs["content_type"] == "text/csv"
        assert "id,value,label" in written_csv[0]

    def test_read_csv_roundtrip(self, mock_blob: MagicMock, sample_dataframe: pd.DataFrame) -> None:
        mock_blob.download_as_bytes.return_value = sample_dataframe.to_csv(index=False).encode()
        result = gcs.read_csv("gs://b/data.csv")
        pd.testing.assert_frame_equal(result, sample_dataframe)

    def test_write_parquet_sets_content_type(
        self, mock_blob: MagicMock, sample_dataframe: pd.DataFrame
    ) -> None:
        gcs.write_parquet(sample_dataframe, "gs://b/data.parquet")
        _, kwargs = mock_blob.upload_from_string.call_args
        assert kwargs["content_type"] == "application/octet-stream"

    def test_read_json(self, mock_blob: MagicMock) -> None:
        mock_blob.download_as_text.return_value = json.dumps({"a": 1})
        assert gcs.read_json("gs://b/data.json") == {"a": 1}

    def test_write_json(self, mock_blob: MagicMock) -> None:
        gcs.write_json({"a": 1}, "gs://b/data.json")
        payload, kwargs = mock_blob.upload_from_string.call_args
        assert json.loads(payload[0]) == {"a": 1}
        assert kwargs["content_type"] == "application/json"
