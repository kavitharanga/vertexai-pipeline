"""Pydantic configuration schemas for pipeline parameters and GCP environment."""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_GCP_PROJECT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_GCS_URI_PATTERN = re.compile(r"^gs://[a-z0-9][a-z0-9._-]{1,221}[a-z0-9](/.*)?$")


class AcceleratorType(str, Enum):
    """Supported Vertex AI / GKE accelerator types for pipeline compute."""

    NONE = "ACCELERATOR_TYPE_UNSPECIFIED"
    NVIDIA_T4 = "NVIDIA_TESLA_T4"
    NVIDIA_V100 = "NVIDIA_TESLA_V100"
    NVIDIA_A100 = "NVIDIA_TESLA_A100"
    NVIDIA_L4 = "NVIDIA_L4"
    NVIDIA_H100_80GB = "NVIDIA_H100_80GB"
    TPU_V5E = "TPU_V5_LITEPOD"


class MachineConfig(BaseModel):
    """Compute resource configuration applied to a single pipeline step.

    Attributes:
        machine_type: GCE machine type, e.g. ``"n1-standard-4"``.
        cpu_limit: Number of vCPUs requested for the step container.
        memory_limit_gb: Memory, in GiB, requested for the step container.
        accelerator_type: Optional accelerator attached to the step.
        accelerator_count: Number of accelerators to attach. Must be ``0``
            when ``accelerator_type`` is :attr:`AcceleratorType.NONE`.
    """

    model_config = {"frozen": True}

    machine_type: str = Field(default="n1-standard-4", min_length=1)
    cpu_limit: float = Field(default=4.0, gt=0, le=96)
    memory_limit_gb: float = Field(default=16.0, gt=0, le=624)
    accelerator_type: AcceleratorType = AcceleratorType.NONE
    accelerator_count: int = Field(default=0, ge=0, le=16)

    @field_validator("accelerator_count")
    @classmethod
    def _validate_accelerator_pairing(cls, v: int, info: object) -> int:
        """Ensure accelerator_count is 0 when no accelerator type is set."""
        values = getattr(info, "data", {})
        accel_type = values.get("accelerator_type", AcceleratorType.NONE)
        if accel_type is AcceleratorType.NONE and v != 0:
            raise ValueError("accelerator_count must be 0 when accelerator_type is NONE")
        if accel_type is not AcceleratorType.NONE and v == 0:
            raise ValueError("accelerator_count must be >= 1 when an accelerator_type is set")
        return v


class PipelineConfig(BaseModel):
    """Top-level configuration for a Vertex AI pipeline run.

    Attributes:
        project_id: GCP project ID the pipeline executes in.
        region: GCP region, e.g. ``"us-central1"``.
        pipeline_root: GCS URI used by Vertex AI to stage pipeline artifacts.
        pipeline_name: Human-readable, DNS-safe pipeline name.
        pipeline_description: Free-text description shown in the Vertex AI console.
        service_account: Service account email the pipeline runs as. If
            ``None``, the project's default Compute Engine service account is used.
        enable_caching: Whether Vertex AI should reuse cached step outputs.
        network: Optional VPC network (full resource name) for private execution.
        labels: Key/value labels attached to the PipelineJob for cost tracking.
    """

    model_config = {"frozen": True}

    project_id: str = Field(..., min_length=6, max_length=30)
    region: str = Field(default="us-central1", min_length=1)
    pipeline_root: str
    pipeline_name: str = Field(..., min_length=1, max_length=128)
    pipeline_description: str = ""
    service_account: str | None = None
    enable_caching: bool = True
    network: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)

    @field_validator("project_id")
    @classmethod
    def _validate_project_id(cls, v: str) -> str:
        """Validate GCP project ID format (lowercase letters, digits, hyphens)."""
        if not _GCP_PROJECT_ID_PATTERN.match(v):
            raise ValueError(
                f"'{v}' is not a valid GCP project ID "
                "(6-30 chars, lowercase letters/digits/hyphens, must start with a letter)"
            )
        return v

    @field_validator("pipeline_root")
    @classmethod
    def _validate_pipeline_root(cls, v: str) -> str:
        """Validate that pipeline_root is a well-formed gs:// URI."""
        if not _GCS_URI_PATTERN.match(v):
            raise ValueError(f"pipeline_root '{v}' must be a valid gs:// URI")
        return v.rstrip("/")

    @field_validator("pipeline_name")
    @classmethod
    def _validate_pipeline_name(cls, v: str) -> str:
        """Validate pipeline_name is DNS-1035 compatible, as required by Vertex AI."""
        if not re.match(r"^[a-z][a-z0-9-]*$", v):
            raise ValueError(f"pipeline_name '{v}' must match pattern '^[a-z][a-z0-9-]*$'")
        return v


class GCPEnvironmentConfig(BaseSettings):
    """Environment-driven GCP settings, loaded from env vars or a ``.env`` file.

    Reads variables prefixed with ``SFL_GCP_`` (case-insensitive), e.g.
    ``SFL_GCP_PROJECT_ID``, ``SFL_GCP_REGION``, ``SFL_GCP_STAGING_BUCKET``.
    """

    model_config = SettingsConfigDict(
        env_prefix="SFL_GCP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_id: str
    region: str = "us-central1"
    staging_bucket: str
    service_account: str | None = None

    @field_validator("staging_bucket")
    @classmethod
    def _validate_staging_bucket(cls, v: str) -> str:
        """Normalize a bucket name or gs:// URI into a bare bucket name."""
        return v.removeprefix("gs://").rstrip("/")
