"""Tests for Pydantic configuration schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from sfl_vertex_pipelines.utils.config_schemas import (
    AcceleratorType,
    GCPEnvironmentConfig,
    MachineConfig,
    PipelineConfig,
)


class TestMachineConfig:
    """Tests for MachineConfig."""

    def test_defaults_are_valid(self) -> None:
        config = MachineConfig()
        assert config.machine_type == "n1-standard-4"
        assert config.accelerator_type is AcceleratorType.NONE
        assert config.accelerator_count == 0

    def test_accelerator_requires_nonzero_count(self) -> None:
        with pytest.raises(ValidationError, match="accelerator_count must be >= 1"):
            MachineConfig(accelerator_type=AcceleratorType.NVIDIA_T4, accelerator_count=0)

    def test_no_accelerator_requires_zero_count(self) -> None:
        with pytest.raises(ValidationError, match="accelerator_count must be 0"):
            MachineConfig(accelerator_type=AcceleratorType.NONE, accelerator_count=2)

    def test_valid_accelerator_pairing(self) -> None:
        config = MachineConfig(accelerator_type=AcceleratorType.NVIDIA_T4, accelerator_count=1)
        assert config.accelerator_count == 1

    def test_is_frozen(self) -> None:
        config = MachineConfig()
        with pytest.raises(ValidationError):
            config.cpu_limit = 8.0  # type: ignore[misc]


class TestPipelineConfig:
    """Tests for PipelineConfig."""

    def _base_kwargs(self) -> dict[str, object]:
        return {
            "project_id": "my-test-project",
            "pipeline_root": "gs://my-bucket/root",
            "pipeline_name": "my-pipeline",
        }

    def test_valid_config(self) -> None:
        config = PipelineConfig(**self._base_kwargs())
        assert config.project_id == "my-test-project"
        assert config.pipeline_root == "gs://my-bucket/root"

    def test_strips_trailing_slash_from_pipeline_root(self) -> None:
        kwargs = self._base_kwargs()
        kwargs["pipeline_root"] = "gs://my-bucket/root/"
        config = PipelineConfig(**kwargs)
        assert config.pipeline_root == "gs://my-bucket/root"

    @pytest.mark.parametrize(
        "bad_project_id", ["Has-Upper", "1starts-with-digit", "has_underscore"]
    )
    def test_invalid_project_id_format(self, bad_project_id: str) -> None:
        kwargs = self._base_kwargs()
        kwargs["project_id"] = bad_project_id
        with pytest.raises(ValidationError, match="not a valid GCP project ID"):
            PipelineConfig(**kwargs)

    @pytest.mark.parametrize("bad_project_id", ["ab", "x" * 40])
    def test_invalid_project_id_length(self, bad_project_id: str) -> None:
        kwargs = self._base_kwargs()
        kwargs["project_id"] = bad_project_id
        with pytest.raises(ValidationError, match=r"string_too_short|string_too_long"):
            PipelineConfig(**kwargs)

    def test_invalid_pipeline_root_rejects_non_gcs_uri(self) -> None:
        kwargs = self._base_kwargs()
        kwargs["pipeline_root"] = "s3://wrong-scheme/root"
        with pytest.raises(ValidationError, match="must be a valid gs:// URI"):
            PipelineConfig(**kwargs)

    @pytest.mark.parametrize(
        "bad_name", ["Has-Upper-Case", "1-starts-with-digit", "has_underscore"]
    )
    def test_invalid_pipeline_name(self, bad_name: str) -> None:
        kwargs = self._base_kwargs()
        kwargs["pipeline_name"] = bad_name
        with pytest.raises(ValidationError, match="must match pattern"):
            PipelineConfig(**kwargs)

    def test_default_labels_is_empty_dict(self) -> None:
        config = PipelineConfig(**self._base_kwargs())
        assert config.labels == {}


class TestGCPEnvironmentConfig:
    """Tests for the env-driven GCPEnvironmentConfig settings model."""

    def test_reads_from_env_prefix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SFL_GCP_PROJECT_ID", "env-project")
        monkeypatch.setenv("SFL_GCP_STAGING_BUCKET", "gs://env-bucket/")
        monkeypatch.setenv("SFL_GCP_REGION", "europe-west4")

        config = GCPEnvironmentConfig()

        assert config.project_id == "env-project"
        assert config.region == "europe-west4"
        assert config.staging_bucket == "env-bucket"

    def test_missing_required_env_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SFL_GCP_PROJECT_ID", raising=False)
        monkeypatch.delenv("SFL_GCP_STAGING_BUCKET", raising=False)
        with pytest.raises(ValidationError):
            GCPEnvironmentConfig(_env_file=None)
