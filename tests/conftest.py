"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest

from sfl_vertex_pipelines.utils.config_schemas import MachineConfig, PipelineConfig


@pytest.fixture
def pipeline_config() -> PipelineConfig:
    """A valid PipelineConfig usable across pipeline_builder tests."""
    return PipelineConfig(
        project_id="my-test-project",
        region="us-central1",
        pipeline_root="gs://my-test-bucket/pipeline-root",
        pipeline_name="test-pipeline",
        pipeline_description="A pipeline used in unit tests.",
        service_account="pipelines@my-test-project.iam.gserviceaccount.com",
        enable_caching=True,
        labels={"team": "mlops-platform"},
    )


@pytest.fixture
def machine_config() -> MachineConfig:
    """A valid default MachineConfig."""
    return MachineConfig()


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """A small DataFrame for GCS/BigQuery I/O tests."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3],
            "value": [10.5, 20.25, 30.75],
            "label": ["a", "b", "c"],
        }
    )


@pytest.fixture(autouse=True)
def _reset_gcp_client_caches() -> Iterator[None]:
    """Clear lru_cache-wrapped GCP client factories between tests.

    Prevents a client created against one test's mocked constructor from
    leaking into a later test that expects a fresh mock.
    """
    yield
    from sfl_vertex_pipelines.utils import bigquery as bq_utils
    from sfl_vertex_pipelines.utils import gcs as gcs_utils

    gcs_utils._client.cache_clear()
    bq_utils._client.cache_clear()
