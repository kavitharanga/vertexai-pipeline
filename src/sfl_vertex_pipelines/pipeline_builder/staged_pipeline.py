"""Config-driven, multi-stage batch pipelines.

Generalizes batch inference (and any other multi-step batch job, CV or
non-CV) into a single reusable pipeline shape: an ordered list of stages,
each a plain Python function, declared entirely in a ``pipeline_config.yaml``
rather than hand-wired ``@dsl.pipeline`` code.

Stage function contract
    Every stage entrypoint must have the signature::

        def stage_fn(input_uri: str, output_prefix: str, **extra) -> str:
            ...
            return output_uri  # a URI under output_prefix

    ``input_uri`` is the previous stage's output (or the pipeline's initial
    input for the first stage). ``output_prefix`` is a GCS prefix the
    framework computes from ``pipeline_root``/``pipeline_name``/stage name;
    the function decides the exact object(s) to write under it and returns
    the URI downstream stages should read. Any additional named parameters
    are bound from that stage's ``params:`` mapping in the YAML config.

Execution modes
    ``sequential`` -- the stage function runs once over the whole input.

    ``parallel`` -- the framework lists the objects under ``input_uri``,
    partitions them into ``shard_count`` manifests, and runs the *same*
    stage function once per shard via ``dsl.ParallelFor``, then merges the
    per-shard output URIs into a single manifest file before the next stage.
    A stage immediately after a ``parallel`` stage receives that manifest's
    URI as its ``input_uri`` -- a JSON array of the URIs each shard produced
    (read it with :func:`read_manifest`) -- not a single data file.
"""

# NOTE: This module intentionally does NOT use `from __future__ import
# annotations` -- it defines `@dsl.component`/`@dsl.pipeline` functions
# directly (`_shard_by_listing`, `_merge_shard_outputs`, and the pipeline
# built in `GenericBatchPipeline.define`), which need live type annotations
# for KFP to introspect correctly (see the matching note in
# pipeline_builder/components.py). Self-referential return annotations below
# (`StageConfig`, `ConfigDrivenBatchPipeline`) are quoted as string literals
# instead, which works regardless of the future-annotations setting.
import inspect
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from kfp import dsl
from pydantic import BaseModel, Field, field_validator, model_validator

from sfl_vertex_pipelines.pipeline_builder.base import BasePipeline
from sfl_vertex_pipelines.pipeline_builder.components import (
    DEFAULT_BASE_IMAGE,
    apply_resources,
    make_python_component,
)
from sfl_vertex_pipelines.pipeline_builder.runner import load_callable
from sfl_vertex_pipelines.utils.config_schemas import MachineConfig, PipelineConfig
from sfl_vertex_pipelines.utils.logging_utils import get_logger

logger = get_logger(__name__)

_TODO_PREFIX = "TODO_"

#: Fixed names every stage function's first two parameters must use.
_REQUIRED_STAGE_PARAMS = ("input_uri", "output_prefix")


class ConfigurationError(ValueError):
    """Raised when a ``pipeline_config.yaml`` is invalid or has unfilled placeholders."""


class ExecutionMode(str, Enum):
    """How a stage's entrypoint is invoked relative to its input."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"


class StageConfig(BaseModel):
    """Declarative definition of one pipeline stage, as written in ``pipeline_config.yaml``.

    Attributes:
        name: Stage name. Used to derive its GCS output prefix and as its
            component's display name.
        entrypoint: ``"module.path:function_name"`` reference to the stage's
            implementation, dynamically imported at pipeline-build time via
            :func:`~sfl_vertex_pipelines.pipeline_builder.runner.load_callable`.
        execution_mode: :class:`ExecutionMode.SEQUENTIAL` (run once) or
            :class:`ExecutionMode.PARALLEL` (shard and fan out).
        shard_count: Number of parallel shards. Required (and must be >= 1)
            when ``execution_mode`` is ``parallel``; ignored otherwise.
        machine_config: Compute resources applied to every task this stage creates.
        base_image: Container image the stage runs in.
        packages_to_install: Extra pip packages the stage's entrypoint needs.
        params: Static values bound to any of the entrypoint's parameters
            beyond the required ``input_uri``/``output_prefix``.
    """

    model_config = {"frozen": True}

    name: str = Field(..., min_length=1, pattern=r"^[a-z][a-z0-9_-]*$")
    entrypoint: str = Field(..., min_length=3)
    execution_mode: ExecutionMode = ExecutionMode.SEQUENTIAL
    shard_count: int | None = Field(default=None, ge=1)
    machine_config: MachineConfig = Field(default_factory=MachineConfig)
    base_image: str = DEFAULT_BASE_IMAGE
    packages_to_install: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("entrypoint")
    @classmethod
    def _validate_entrypoint_form(cls, v: str) -> str:
        """Validate entrypoint is a 'module.path:attribute' reference."""
        if ":" not in v:
            raise ValueError(f"entrypoint '{v}' must be in 'module.path:attribute' form")
        return v

    @model_validator(mode="after")
    def _validate_shard_count_pairing(self) -> "StageConfig":
        """Ensure shard_count is set if and only if execution_mode is parallel."""
        if self.execution_mode is ExecutionMode.PARALLEL and self.shard_count is None:
            raise ValueError(
                f"stage '{self.name}': shard_count is required when execution_mode is parallel"
            )
        if self.execution_mode is ExecutionMode.SEQUENTIAL and self.shard_count is not None:
            raise ValueError(
                f"stage '{self.name}': shard_count is only used when execution_mode is parallel"
            )
        return self


class BatchPipelineConfig(BaseModel):
    """Full declarative definition of a config-driven batch pipeline.

    Attributes:
        pipeline: Project/region/pipeline_root/submission settings.
        input_uri: Default value for the pipeline's ``input_uri`` runtime
            parameter (the first stage's input). Overridable at submission time.
        stages: Ordered list of stages; each stage's output feeds the next
            stage's input.
    """

    model_config = {"frozen": True}

    pipeline: PipelineConfig
    input_uri: str
    stages: list[StageConfig] = Field(..., min_length=1)

    @field_validator("stages")
    @classmethod
    def _validate_unique_stage_names(cls, v: list[StageConfig]) -> list[StageConfig]:
        """Ensure stage names are unique (they key each stage's GCS output prefix)."""
        names = [stage.name for stage in v]
        if len(names) != len(set(names)):
            raise ValueError(f"stage names must be unique, got: {names}")
        return v


def _check_for_placeholders(raw_config: dict[str, Any]) -> None:
    """Raise a clear error if any string value in the raw YAML is an unfilled placeholder.

    Args:
        raw_config: The parsed (but not yet model-validated) YAML document.

    Raises:
        ConfigurationError: Listing every ``"path.to.field"`` still holding a
            ``TODO_``-prefixed placeholder value.
    """
    unfilled: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                _walk(value, f"{path}.{key}" if path else str(key))
        elif isinstance(node, list):
            for i, value in enumerate(node):
                _walk(value, f"{path}[{i}]")
        elif isinstance(node, str) and node.startswith(_TODO_PREFIX):
            unfilled.append(path)

    _walk(raw_config, "")

    if unfilled:
        field_list = ", ".join(sorted(unfilled))
        raise ConfigurationError(
            f"pipeline_config.yaml has unfilled placeholder values: {field_list}. "
            "Edit these fields before compiling/submitting this pipeline."
        )


def load_batch_pipeline_config(config_path: str | Path) -> BatchPipelineConfig:
    """Load and validate a ``pipeline_config.yaml`` file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        The validated :class:`BatchPipelineConfig`.

    Raises:
        ConfigurationError: If any field still holds a ``TODO_`` placeholder.
        pydantic.ValidationError: If the config is otherwise malformed.
    """
    raw_config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    _check_for_placeholders(raw_config)
    return BatchPipelineConfig.model_validate(raw_config)


def _validate_stage_signature(stage_name: str, func: Callable[..., Any]) -> inspect.Signature:
    """Validate a loaded stage entrypoint's signature matches the required contract.

    Args:
        stage_name: Name of the stage (for error messages).
        func: The entrypoint function loaded via :func:`load_callable`.

    Returns:
        The function's ``inspect.Signature``, for binding extra params.

    Raises:
        ConfigurationError: If the function's first two parameters are not
            exactly ``input_uri`` then ``output_prefix``.
    """
    signature = inspect.signature(func)
    param_names = list(signature.parameters.keys())
    if tuple(param_names[: len(_REQUIRED_STAGE_PARAMS)]) != _REQUIRED_STAGE_PARAMS:
        raise ConfigurationError(
            f"stage '{stage_name}' entrypoint must start with parameters "
            f"{_REQUIRED_STAGE_PARAMS!r}, got {tuple(param_names)!r}"
        )
    return signature


def _resolve_stage_params(
    stage_name: str, signature: inspect.Signature, params: dict[str, Any]
) -> dict[str, Any]:
    """Match a stage's static YAML ``params`` against its entrypoint's extra parameters.

    Args:
        stage_name: Name of the stage (for error messages).
        signature: The entrypoint's signature, as returned by :func:`_validate_stage_signature`.
        params: The stage's ``params`` mapping from ``pipeline_config.yaml``.

    Returns:
        A dict of only the extra (non-``input_uri``/``output_prefix``) keyword arguments.

    Raises:
        ConfigurationError: If ``params`` supplies a key the function doesn't
            accept, or the function requires a parameter ``params`` doesn't supply.
    """
    extra_param_names = set(list(signature.parameters.keys())[len(_REQUIRED_STAGE_PARAMS) :])
    unknown = set(params) - extra_param_names
    if unknown:
        raise ConfigurationError(
            f"stage '{stage_name}': params {sorted(unknown)} are not accepted by its entrypoint"
        )
    missing = {
        name
        for name in extra_param_names
        if name not in params and signature.parameters[name].default is inspect.Parameter.empty
    }
    if missing:
        raise ConfigurationError(
            f"stage '{stage_name}': entrypoint requires {sorted(missing)}, not supplied in params"
        )
    return dict(params)


@dsl.component(  # type: ignore[untyped-decorator]
    base_image=DEFAULT_BASE_IMAGE,
    packages_to_install=["google-cloud-storage>=2.16.0"],
)
def _shard_by_listing(input_uri: str, shard_count: int, output_prefix: str) -> list[str]:
    """Partition the objects under a GCS prefix into shard_count manifest files.

    Args:
        input_uri: ``gs://bucket/prefix`` whose objects are partitioned.
        shard_count: Number of shards to produce.
        output_prefix: ``gs://bucket/prefix`` the manifest files are written under.

    Returns:
        The GCS URIs of the (non-empty) shard manifest files, each a JSON
        array of the object URIs assigned to that shard.
    """
    import json

    from google.cloud import storage

    if not input_uri.startswith("gs://"):
        raise ValueError(f"input_uri must be a gs:// URI, got '{input_uri}'")
    bucket_name, _, prefix = input_uri[len("gs://") :].partition("/")

    client = storage.Client()
    object_uris = [
        f"gs://{bucket_name}/{blob.name}" for blob in client.list_blobs(bucket_name, prefix=prefix)
    ]
    if not object_uris:
        raise ValueError(f"No objects found under '{input_uri}'; nothing to shard")

    shards: list[list[str]] = [[] for _ in range(shard_count)]
    for i, uri in enumerate(object_uris):
        shards[i % shard_count].append(uri)

    if not output_prefix.startswith("gs://"):
        raise ValueError(f"output_prefix must be a gs:// URI, got '{output_prefix}'")
    out_bucket_name, _, out_prefix = output_prefix[len("gs://") :].partition("/")
    out_bucket = client.bucket(out_bucket_name)

    manifest_uris = []
    for i, items in enumerate(shards):
        if not items:
            continue
        blob_name = f"{out_prefix.rstrip('/')}/_shard_manifests/shard-{i}.json"
        out_bucket.blob(blob_name).upload_from_string(
            json.dumps(items), content_type="application/json"
        )
        manifest_uris.append(f"gs://{out_bucket_name}/{blob_name}")

    return manifest_uris


@dsl.component(  # type: ignore[untyped-decorator]
    base_image=DEFAULT_BASE_IMAGE,
    packages_to_install=["google-cloud-storage>=2.16.0"],
)
def _merge_shard_outputs(shard_outputs: list[str], output_prefix: str) -> str:
    """Merge the per-shard output URIs of a parallel stage into one manifest.

    Args:
        shard_outputs: The URI each shard's stage invocation returned.
        output_prefix: ``gs://bucket/prefix`` the merged manifest is written under.

    Returns:
        The GCS URI of the merged manifest file (a JSON array of ``shard_outputs``).
    """
    import json

    from google.cloud import storage

    if not output_prefix.startswith("gs://"):
        raise ValueError(f"output_prefix must be a gs:// URI, got '{output_prefix}'")
    bucket_name, _, prefix = output_prefix[len("gs://") :].partition("/")

    blob_name = f"{prefix.rstrip('/')}/merged_manifest.json"
    storage.Client().bucket(bucket_name).blob(blob_name).upload_from_string(
        json.dumps(shard_outputs), content_type="application/json"
    )
    return f"gs://{bucket_name}/{blob_name}"


class GenericBatchPipeline(BasePipeline):
    """A :class:`BasePipeline` whose DAG is built from an ordered list of :class:`StageConfig`.

    Prefer :meth:`from_yaml` / :class:`ConfigDrivenBatchPipeline` over
    constructing this directly, unless building the stage list programmatically.
    """

    def __init__(self, config: PipelineConfig, stages: list[StageConfig]) -> None:
        """Initialize the pipeline.

        Args:
            config: Project, region, pipeline_root, and submission settings.
            stages: Ordered stage definitions; stage N's output feeds stage N+1's input.
        """
        super().__init__(config)
        self.stages = stages

    def _stage_output_prefix(self, stage: StageConfig) -> str:
        """Compute the deterministic GCS output prefix for a stage."""
        return f"{self.config.pipeline_root}/{self.config.pipeline_name}/{stage.name}/"

    def define(self) -> Callable[..., None]:
        """Build the ``@dsl.pipeline`` function wiring every configured stage in order."""
        stages = self.stages
        output_prefixes = [self._stage_output_prefix(stage) for stage in stages]

        loaded: list[tuple[StageConfig, Callable[..., Any], dict[str, Any]]] = []
        for stage in stages:
            func = load_callable(stage.entrypoint)
            signature = _validate_stage_signature(stage.name, func)
            extra_kwargs = _resolve_stage_params(stage.name, signature, stage.params)
            loaded.append((stage, func, extra_kwargs))

        @dsl.pipeline(  # type: ignore[untyped-decorator]
            name=self.config.pipeline_name,
            description=self.config.pipeline_description,
        )
        def pipeline(input_uri: str) -> None:
            current_uri = input_uri
            for (stage, func, extra_kwargs), output_prefix in zip(
                loaded, output_prefixes, strict=True
            ):
                component = make_python_component(
                    func,
                    base_image=stage.base_image,
                    packages_to_install=stage.packages_to_install,
                )

                if stage.execution_mode is ExecutionMode.SEQUENTIAL:
                    task = component(
                        input_uri=current_uri, output_prefix=output_prefix, **extra_kwargs
                    )
                    apply_resources(task, stage.machine_config)
                    current_uri = task.output
                else:
                    shard_task = _shard_by_listing(
                        input_uri=current_uri,
                        shard_count=stage.shard_count,
                        output_prefix=output_prefix,
                    )
                    with dsl.ParallelFor(
                        shard_task.output, parallelism=stage.shard_count
                    ) as shard_uri:
                        shard_process_task = component(
                            input_uri=shard_uri, output_prefix=output_prefix, **extra_kwargs
                        )
                        apply_resources(shard_process_task, stage.machine_config)
                    merge_task = _merge_shard_outputs(
                        shard_outputs=dsl.Collected(shard_process_task.output),
                        output_prefix=output_prefix,
                    )
                    current_uri = merge_task.output

        return pipeline  # type: ignore[no-any-return]


class ConfigDrivenBatchPipeline(GenericBatchPipeline):
    """A :class:`GenericBatchPipeline` loaded directly from a ``pipeline_config.yaml``."""

    def __init__(self, batch_config: BatchPipelineConfig) -> None:
        """Initialize from an already-loaded :class:`BatchPipelineConfig`.

        Args:
            batch_config: The validated config, as returned by :func:`load_batch_pipeline_config`.
        """
        super().__init__(batch_config.pipeline, batch_config.stages)
        self.batch_config = batch_config

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "ConfigDrivenBatchPipeline":
        """Load and validate ``config_path``, returning a ready-to-run pipeline.

        Args:
            config_path: Path to a ``pipeline_config.yaml`` file.

        Returns:
            A :class:`ConfigDrivenBatchPipeline` instance.
        """
        return cls(load_batch_pipeline_config(config_path))

    def default_parameter_values(self) -> dict[str, Any]:
        """Return the pipeline's default runtime parameter values from the config.

        Returns:
            ``{"input_uri": self.batch_config.input_uri}``, suitable as a
            starting point for ``.run(parameter_values=...)``, overridable by
            the caller before submission.
        """
        return {"input_uri": self.batch_config.input_uri}
