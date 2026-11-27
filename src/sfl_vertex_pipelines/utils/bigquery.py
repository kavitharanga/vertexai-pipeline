"""BigQuery extraction and table-loading utilities for pipeline components."""

from __future__ import annotations

from functools import lru_cache
from typing import cast

import pandas as pd
from google.api_core.exceptions import NotFound
from google.cloud import bigquery

from sfl_vertex_pipelines.utils.logging_utils import get_logger

logger = get_logger(__name__)

#: Default write behavior for :func:`load_dataframe_to_table`.
DEFAULT_WRITE_DISPOSITION = bigquery.WriteDisposition.WRITE_TRUNCATE


@lru_cache(maxsize=1)
def _client(project: str | None = None) -> bigquery.Client:
    """Return a process-wide cached ``bigquery.Client`` (ADC-authenticated)."""
    return bigquery.Client(project=project)


def run_query(
    query: str,
    *,
    project: str | None = None,
    use_bqstorage: bool = True,
    query_parameters: list[bigquery.ScalarQueryParameter] | None = None,
) -> pd.DataFrame:
    """Execute a SQL query and return the results as a DataFrame.

    Args:
        query: Standard SQL query text.
        project: GCP project to bill the query to. Defaults to ADC's project.
        use_bqstorage: Use the BigQuery Storage API for faster downloads of
            large result sets. Requires the ``google-cloud-bigquery-storage``
            dependency (declared by this package).
        query_parameters: Optional parameterized-query bindings, to guard
            against SQL injection when interpolating user-supplied values.

    Returns:
        Query results as a DataFrame.

    Example:
        >>> df = run_query(
        ...     "SELECT * FROM `proj.dataset.table` WHERE region = @region",
        ...     query_parameters=[bigquery.ScalarQueryParameter("region", "STRING", "us")],
        ... )
    """
    client = _client(project)
    job_config = bigquery.QueryJobConfig(query_parameters=query_parameters or [])
    logger.info("Running BigQuery query (%d chars)", len(query))
    query_job = client.query(query, job_config=job_config)
    result = query_job.result()
    df = result.to_dataframe(create_bqstorage_client=use_bqstorage)
    logger.info("Query returned %d rows, %d columns", len(df), len(df.columns))
    return df


def table_exists(table_id: str, *, project: str | None = None) -> bool:
    """Check whether a BigQuery table exists.

    Args:
        table_id: Fully-qualified table ID: ``"project.dataset.table"``.
        project: GCP project for the client. Defaults to ADC's project.

    Returns:
        ``True`` if the table exists, ``False`` otherwise.
    """
    client = _client(project)
    try:
        client.get_table(table_id)
    except NotFound:
        return False
    return True


def create_dataset_if_not_exists(
    dataset_id: str,
    *,
    project: str | None = None,
    location: str = "US",
) -> bigquery.Dataset:
    """Create a BigQuery dataset if it does not already exist.

    Args:
        dataset_id: Dataset ID, either bare (``"my_dataset"``) or fully
            qualified (``"project.my_dataset"``).
        project: GCP project for the client. Defaults to ADC's project.
        location: Dataset location/region. Defaults to ``"US"``.

    Returns:
        The existing or newly created ``bigquery.Dataset``.
    """
    client = _client(project)
    dataset_ref = bigquery.DatasetReference.from_string(
        dataset_id, default_project=project or client.project
    )
    try:
        return client.get_dataset(dataset_ref)
    except NotFound:
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = location
        logger.info("Creating BigQuery dataset %s in %s", dataset_id, location)
        return client.create_dataset(dataset)


def load_dataframe_to_table(
    df: pd.DataFrame,
    table_id: str,
    *,
    project: str | None = None,
    write_disposition: str = DEFAULT_WRITE_DISPOSITION,
    schema: list[bigquery.SchemaField] | None = None,
) -> bigquery.TableReference:
    """Load a DataFrame into a BigQuery table.

    Args:
        df: DataFrame to load.
        table_id: Fully-qualified destination table ID: ``"project.dataset.table"``.
        project: GCP project for the client. Defaults to ADC's project.
        write_disposition: One of ``bigquery.WriteDisposition`` values.
            Defaults to ``WRITE_TRUNCATE`` (overwrite).
        schema: Optional explicit schema. If omitted, BigQuery autodetects
            the schema from the DataFrame's dtypes.

    Returns:
        The destination ``bigquery.TableReference``.
    """
    client = _client(project)
    job_config = bigquery.LoadJobConfig(
        write_disposition=write_disposition,
        schema=schema,
        autodetect=schema is None,
    )
    logger.info("Loading %d rows into %s (disposition=%s)", len(df), table_id, write_disposition)
    load_job = client.load_table_from_dataframe(df, table_id, job_config=job_config)
    load_job.result()
    table = client.get_table(table_id)
    logger.info("Loaded %s: %d total rows", table_id, table.num_rows)
    return cast(bigquery.TableReference, table.reference)


def extract_table_to_gcs(
    table_id: str,
    destination_gcs_uri: str,
    *,
    project: str | None = None,
    export_format: str = bigquery.DestinationFormat.PARQUET,
) -> str:
    """Export a BigQuery table to GCS (supports sharded ``*`` URIs for large tables).

    Args:
        table_id: Fully-qualified source table ID: ``"project.dataset.table"``.
        destination_gcs_uri: Destination URI, e.g. ``"gs://bucket/exports/part-*.parquet"``.
        project: GCP project for the client. Defaults to ADC's project.
        export_format: One of ``bigquery.DestinationFormat`` values. Defaults to Parquet.

    Returns:
        The ``destination_gcs_uri`` the table was exported to.
    """
    client = _client(project)
    table_ref = bigquery.TableReference.from_string(table_id, default_project=client.project)
    job_config = bigquery.ExtractJobConfig(  # type: ignore[no-untyped-call]
        destination_format=export_format
    )
    logger.info("Extracting %s to %s", table_id, destination_gcs_uri)
    extract_job = client.extract_table(table_ref, destination_gcs_uri, job_config=job_config)
    extract_job.result()
    return destination_gcs_uri
