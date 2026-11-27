"""Google Cloud Storage I/O helpers for pipeline components and local scripts.

All functions accept and return ``gs://bucket/path`` URIs so call sites never
need to manually split bucket/blob names or manage client lifecycles.
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from typing import Any, cast
from urllib.parse import urlsplit

import pandas as pd
from google.cloud import storage

from sfl_vertex_pipelines.utils.logging_utils import get_logger

logger = get_logger(__name__)


class GCSPathError(ValueError):
    """Raised when a string is not a valid ``gs://bucket/path`` URI."""


def _split_gcs_uri(gcs_uri: str) -> tuple[str, str]:
    """Split a ``gs://bucket/path/to/object`` URI into (bucket, blob_name).

    Args:
        gcs_uri: A fully-qualified GCS URI.

    Returns:
        A ``(bucket_name, blob_name)`` tuple.

    Raises:
        GCSPathError: If ``gcs_uri`` does not use the ``gs://`` scheme or is
            missing a bucket/object path.
    """
    parts = urlsplit(gcs_uri)
    if parts.scheme != "gs" or not parts.netloc:
        raise GCSPathError(f"'{gcs_uri}' is not a valid gs:// URI")
    blob_name = parts.path.lstrip("/")
    if not blob_name:
        raise GCSPathError(f"'{gcs_uri}' is missing an object path after the bucket")
    return parts.netloc, blob_name


@lru_cache(maxsize=1)
def _client() -> storage.Client:
    """Return a process-wide cached ``storage.Client`` (ADC-authenticated)."""
    return storage.Client()


def get_blob(gcs_uri: str) -> storage.Blob:
    """Return a ``storage.Blob`` handle for a ``gs://`` URI without fetching it.

    Args:
        gcs_uri: Fully-qualified GCS URI, e.g. ``gs://my-bucket/path/file.csv``.

    Returns:
        A lazily-bound ``google.cloud.storage.Blob``.
    """
    bucket_name, blob_name = _split_gcs_uri(gcs_uri)
    return _client().bucket(bucket_name).blob(blob_name)


def blob_exists(gcs_uri: str) -> bool:
    """Check whether an object exists at the given GCS URI.

    Args:
        gcs_uri: Fully-qualified GCS URI to check.

    Returns:
        ``True`` if the object exists, ``False`` otherwise.
    """
    return bool(get_blob(gcs_uri).exists())


def list_blobs(gcs_uri_prefix: str) -> list[str]:
    """List object URIs under a ``gs://bucket/prefix`` location.

    Args:
        gcs_uri_prefix: A ``gs://`` URI whose path component is treated as a prefix.

    Returns:
        Fully-qualified ``gs://`` URIs for every matching object, sorted.
    """
    bucket_name, prefix = _split_gcs_uri(gcs_uri_prefix)
    blobs = _client().list_blobs(bucket_name, prefix=prefix)
    return sorted(f"gs://{bucket_name}/{blob.name}" for blob in blobs)


def upload_file(local_path: str, gcs_uri: str, *, content_type: str | None = None) -> str:
    """Upload a local file to GCS.

    Args:
        local_path: Path to the local file to upload.
        gcs_uri: Destination ``gs://bucket/path`` URI.
        content_type: Optional MIME type override.

    Returns:
        The destination ``gcs_uri``, for chaining.
    """
    blob = get_blob(gcs_uri)
    blob.upload_from_filename(local_path, content_type=content_type)
    logger.info("Uploaded %s to %s", local_path, gcs_uri)
    return gcs_uri


def download_file(gcs_uri: str, local_path: str) -> str:
    """Download a GCS object to a local file path.

    Args:
        gcs_uri: Source ``gs://bucket/path`` URI.
        local_path: Local destination path. Parent directories are not created.

    Returns:
        The ``local_path`` the object was written to.
    """
    blob = get_blob(gcs_uri)
    blob.download_to_filename(local_path)
    logger.info("Downloaded %s to %s", gcs_uri, local_path)
    return local_path


def upload_model_artifact(local_path: str, gcs_uri: str) -> str:
    """Upload a serialized model artifact (pickle, joblib, SavedModel archive, etc.).

    Thin, intent-revealing alias over :func:`upload_file` used at model-export
    call sites so pipeline code reads clearly (``upload_model_artifact`` vs. a
    generic ``upload_file``).

    Args:
        local_path: Path to the local model artifact file.
        gcs_uri: Destination ``gs://bucket/path`` URI.

    Returns:
        The destination ``gcs_uri``.
    """
    return upload_file(local_path, gcs_uri, content_type="application/octet-stream")


def download_model_artifact(gcs_uri: str, local_path: str) -> str:
    """Download a serialized model artifact from GCS.

    Args:
        gcs_uri: Source ``gs://bucket/path`` URI.
        local_path: Local destination path.

    Returns:
        The ``local_path`` the artifact was written to.
    """
    return download_file(gcs_uri, local_path)


def read_csv(gcs_uri: str, **pandas_kwargs: Any) -> pd.DataFrame:
    """Read a CSV object from GCS directly into a DataFrame.

    Args:
        gcs_uri: Source ``gs://bucket/path.csv`` URI.
        **pandas_kwargs: Forwarded to :func:`pandas.read_csv`.

    Returns:
        The parsed DataFrame.
    """
    data = get_blob(gcs_uri).download_as_bytes()
    return cast(pd.DataFrame, pd.read_csv(io.BytesIO(data), **pandas_kwargs))


def write_csv(df: pd.DataFrame, gcs_uri: str, *, index: bool = False, **pandas_kwargs: Any) -> str:
    """Write a DataFrame to GCS as CSV.

    Args:
        df: DataFrame to serialize.
        gcs_uri: Destination ``gs://bucket/path.csv`` URI.
        index: Whether to write the DataFrame index. Defaults to ``False``.
        **pandas_kwargs: Forwarded to :meth:`pandas.DataFrame.to_csv`.

    Returns:
        The destination ``gcs_uri``.
    """
    buffer = io.StringIO()
    df.to_csv(buffer, index=index, **pandas_kwargs)
    get_blob(gcs_uri).upload_from_string(buffer.getvalue(), content_type="text/csv")
    logger.info("Wrote CSV (%d rows) to %s", len(df), gcs_uri)
    return gcs_uri


def read_parquet(gcs_uri: str, **pandas_kwargs: Any) -> pd.DataFrame:
    """Read a Parquet object from GCS directly into a DataFrame.

    Args:
        gcs_uri: Source ``gs://bucket/path.parquet`` URI.
        **pandas_kwargs: Forwarded to :func:`pandas.read_parquet`.

    Returns:
        The parsed DataFrame.
    """
    data = get_blob(gcs_uri).download_as_bytes()
    return pd.read_parquet(io.BytesIO(data), **pandas_kwargs)


def write_parquet(
    df: pd.DataFrame, gcs_uri: str, *, index: bool = False, **pandas_kwargs: Any
) -> str:
    """Write a DataFrame to GCS as Parquet.

    Args:
        df: DataFrame to serialize.
        gcs_uri: Destination ``gs://bucket/path.parquet`` URI.
        index: Whether to write the DataFrame index. Defaults to ``False``.
        **pandas_kwargs: Forwarded to :meth:`pandas.DataFrame.to_parquet`.

    Returns:
        The destination ``gcs_uri``.
    """
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=index, **pandas_kwargs)
    get_blob(gcs_uri).upload_from_string(buffer.getvalue(), content_type="application/octet-stream")
    logger.info("Wrote Parquet (%d rows) to %s", len(df), gcs_uri)
    return gcs_uri


def read_json(gcs_uri: str) -> Any:
    """Read and parse a JSON object from GCS.

    Args:
        gcs_uri: Source ``gs://bucket/path.json`` URI.

    Returns:
        The parsed JSON value (dict, list, or scalar).
    """
    data = get_blob(gcs_uri).download_as_text()
    return json.loads(data)


def write_json(obj: Any, gcs_uri: str, *, indent: int | None = 2) -> str:
    """Serialize an object to JSON and write it to GCS.

    Args:
        obj: A JSON-serializable Python object.
        gcs_uri: Destination ``gs://bucket/path.json`` URI.
        indent: Indentation passed to :func:`json.dumps`. Defaults to ``2``.

    Returns:
        The destination ``gcs_uri``.
    """
    payload = json.dumps(obj, indent=indent, default=str)
    get_blob(gcs_uri).upload_from_string(payload, content_type="application/json")
    logger.info("Wrote JSON to %s", gcs_uri)
    return gcs_uri
