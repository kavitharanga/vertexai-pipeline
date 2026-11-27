"""Tests for the config-driven, multi-stage batch pipeline (staged_pipeline)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import ValidationError
from pytest_mock import MockerFixture

from sfl_vertex_pipelines.pipeline_builder.staged_pipeline import (
    BatchPipelineConfig,
    ConfigDrivenBatchPipeline,
    ConfigurationError,
    ExecutionMode,
    GenericBatchPipeline,
    StageConfig,
    _merge_shard_outputs,
    _resolve_stage_params,
    _shard_by_listing,
    _validate_stage_signature,
    load_batch_pipeline_config,
)
from sfl_vertex_pipelines.utils.config_schemas import PipelineConfig
from tests.pipeline_builder.fixtures import stage_functions

_FIXTURES_MODULE = "tests.pipeline_builder.fixtures.stage_functions"


def _valid_raw_config(tmp_path: Path, pipeline_root: str | None = None) -> dict:
    return {
        "pipeline": {
            "project_id": "my-test-project",
            "pipeline_root": pipeline_root or f"gs://my-bucket/{tmp_path.name}",
            "pipeline_name": "test-batch-pipeline",
        },
        "input_uri": "gs://my-bucket/raw-input",
        "stages": [
            {
                "name": "preprocessing",
                "entrypoint": f"{_FIXTURES_MODULE}:preprocess",
                "execution_mode": "sequential",
                "params": {"threshold": 0.5},
            },
            {
                "name": "inference",
                "entrypoint": f"{_FIXTURES_MODULE}:infer",
                "execution_mode": "parallel",
                "shard_count": 5,
                "params": {"model_uri": "gs://my-bucket/model.pkl"},
            },
            {
                "name": "postprocessing",
                "entrypoint": f"{_FIXTURES_MODULE}:postprocess",
                "execution_mode": "sequential",
            },
        ],
    }


class TestStageConfig:
    def test_valid_sequential_stage(self) -> None:
        stage = StageConfig(name="preprocessing", entrypoint="mod:func")
        assert stage.execution_mode is ExecutionMode.SEQUENTIAL
        assert stage.shard_count is None

    def test_valid_parallel_stage(self) -> None:
        stage = StageConfig(
            name="infer", entrypoint="mod:func", execution_mode="parallel", shard_count=10
        )
        assert stage.shard_count == 10

    def test_parallel_without_shard_count_rejected(self) -> None:
        with pytest.raises(ValidationError, match="shard_count is required"):
            StageConfig(name="infer", entrypoint="mod:func", execution_mode="parallel")

    def test_sequential_with_shard_count_rejected(self) -> None:
        with pytest.raises(ValidationError, match="shard_count is only used"):
            StageConfig(
                name="infer", entrypoint="mod:func", execution_mode="sequential", shard_count=5
            )

    def test_entrypoint_requires_colon(self) -> None:
        with pytest.raises(ValidationError, match=r"must be in 'module\.path:attribute' form"):
            StageConfig(name="infer", entrypoint="not-a-reference")

    def test_invalid_name(self) -> None:
        with pytest.raises(ValidationError):
            StageConfig(name="Has-Upper", entrypoint="mod:func")


class TestBatchPipelineConfig:
    def test_valid_config(self, tmp_path: Path) -> None:
        config = BatchPipelineConfig.model_validate(_valid_raw_config(tmp_path))
        assert len(config.stages) == 3
        assert isinstance(config.pipeline, PipelineConfig)

    def test_rejects_duplicate_stage_names(self, tmp_path: Path) -> None:
        raw = _valid_raw_config(tmp_path)
        raw["stages"][1]["name"] = "preprocessing"
        with pytest.raises(ValidationError, match="stage names must be unique"):
            BatchPipelineConfig.model_validate(raw)

    def test_requires_at_least_one_stage(self, tmp_path: Path) -> None:
        raw = _valid_raw_config(tmp_path)
        raw["stages"] = []
        with pytest.raises(ValidationError):
            BatchPipelineConfig.model_validate(raw)


class TestLoadBatchPipelineConfig:
    def test_loads_valid_yaml(self, tmp_path: Path) -> None:
        config_path = tmp_path / "pipeline_config.yaml"
        config_path.write_text(yaml.dump(_valid_raw_config(tmp_path)), encoding="utf-8")

        config = load_batch_pipeline_config(config_path)

        assert config.pipeline.project_id == "my-test-project"
        assert len(config.stages) == 3

    def test_rejects_unfilled_placeholder(self, tmp_path: Path) -> None:
        raw = _valid_raw_config(tmp_path)
        raw["pipeline"]["project_id"] = "TODO_SET_PROJECT_ID"
        config_path = tmp_path / "pipeline_config.yaml"
        config_path.write_text(yaml.dump(raw), encoding="utf-8")

        with pytest.raises(ConfigurationError, match=r"pipeline\.project_id"):
            load_batch_pipeline_config(config_path)

    def test_rejects_multiple_unfilled_placeholders(self, tmp_path: Path) -> None:
        raw = _valid_raw_config(tmp_path)
        raw["pipeline"]["project_id"] = "TODO_SET_PROJECT_ID"
        raw["input_uri"] = "TODO_SET_INPUT_URI"
        config_path = tmp_path / "pipeline_config.yaml"
        config_path.write_text(yaml.dump(raw), encoding="utf-8")

        with pytest.raises(ConfigurationError) as exc_info:
            load_batch_pipeline_config(config_path)
        assert "pipeline.project_id" in str(exc_info.value)
        assert "input_uri" in str(exc_info.value)


class TestValidateStageSignature:
    def test_accepts_matching_signature(self) -> None:
        signature = _validate_stage_signature("preprocessing", stage_functions.preprocess)
        assert list(signature.parameters)[:2] == ["input_uri", "output_prefix"]

    def test_rejects_wrong_parameter_names(self) -> None:
        with pytest.raises(ConfigurationError, match="must start with parameters"):
            _validate_stage_signature("broken", stage_functions.wrong_signature)


class TestResolveStageParams:
    def test_binds_matching_params(self) -> None:
        signature = _validate_stage_signature("preprocessing", stage_functions.preprocess)
        result = _resolve_stage_params("preprocessing", signature, {"threshold": 0.5})
        assert result == {"threshold": 0.5}

    def test_rejects_unknown_param(self) -> None:
        signature = _validate_stage_signature("preprocessing", stage_functions.preprocess)
        with pytest.raises(ConfigurationError, match="are not accepted"):
            _resolve_stage_params("preprocessing", signature, {"threshold": 0.5, "extra": 1})

    def test_rejects_missing_required_param(self) -> None:
        signature = _validate_stage_signature("preprocessing", stage_functions.preprocess)
        with pytest.raises(ConfigurationError, match="requires"):
            _resolve_stage_params("preprocessing", signature, {})


class TestGenericBatchPipelineCompile:
    def test_compiles_sequential_and_parallel_stages(self, tmp_path: Path) -> None:
        config = PipelineConfig(
            project_id="my-test-project",
            pipeline_root=f"gs://my-bucket/{tmp_path.name}",
            pipeline_name="test-batch-pipeline",
        )
        stages = [
            StageConfig(
                name="preprocessing",
                entrypoint=f"{_FIXTURES_MODULE}:preprocess",
                params={"threshold": 0.5},
            ),
            StageConfig(
                name="inference",
                entrypoint=f"{_FIXTURES_MODULE}:infer",
                execution_mode=ExecutionMode.PARALLEL,
                shard_count=5,
                params={"model_uri": "gs://my-bucket/model.pkl"},
            ),
            StageConfig(name="postprocessing", entrypoint=f"{_FIXTURES_MODULE}:postprocess"),
        ]
        pipeline = GenericBatchPipeline(config, stages)

        output_path = pipeline.compile(tmp_path / "compiled.yaml")

        assert output_path.exists()
        compiled_text = output_path.read_text(encoding="utf-8")
        assert "preprocess" in compiled_text
        assert "infer" in compiled_text
        assert "postprocess" in compiled_text
        assert (
            "parallelFor" in compiled_text
            or "ParallelFor" in compiled_text
            or "for-loop" in compiled_text
        )

    def test_fails_fast_on_bad_stage_signature(self, tmp_path: Path) -> None:
        config = PipelineConfig(
            project_id="my-test-project",
            pipeline_root=f"gs://my-bucket/{tmp_path.name}",
            pipeline_name="test-batch-pipeline",
        )
        stages = [StageConfig(name="broken", entrypoint=f"{_FIXTURES_MODULE}:wrong_signature")]
        pipeline = GenericBatchPipeline(config, stages)

        with pytest.raises(ConfigurationError, match="must start with parameters"):
            pipeline.compile(tmp_path / "compiled.yaml")


class TestShardByListing:
    """Exercises _shard_by_listing's underlying function directly (bypassing the container)."""

    def test_partitions_objects_into_shards(self, mocker: MockerFixture) -> None:
        blobs = [MagicMock(name=f"blob{i}") for i in range(5)]
        for i, blob in enumerate(blobs):
            blob.name = f"prefix/item-{i}.png"
        client = MagicMock()
        client.list_blobs.return_value = blobs
        uploaded = {}

        def _fake_blob(blob_name: str) -> MagicMock:
            mock_blob = MagicMock()
            mock_blob.upload_from_string.side_effect = lambda data, **kw: uploaded.__setitem__(
                blob_name, data
            )
            return mock_blob

        bucket = MagicMock()
        bucket.blob.side_effect = _fake_blob
        client.bucket.return_value = bucket
        mocker.patch("google.cloud.storage.Client", return_value=client)

        result = _shard_by_listing.python_func(
            input_uri="gs://my-bucket/prefix",
            shard_count=2,
            output_prefix="gs://my-bucket/out/",
        )

        assert len(result) == 2
        client.list_blobs.assert_called_once_with("my-bucket", prefix="prefix")
        total_items = sum(len(json.loads(uploaded[name])) for name in uploaded)
        assert total_items == 5

    def test_raises_on_non_gcs_input(self) -> None:
        with pytest.raises(ValueError, match="must be a gs:// URI"):
            _shard_by_listing.python_func(
                input_uri="s3://wrong", shard_count=2, output_prefix="gs://b/o"
            )

    def test_raises_when_nothing_to_shard(self, mocker: MockerFixture) -> None:
        client = MagicMock()
        client.list_blobs.return_value = []
        mocker.patch("google.cloud.storage.Client", return_value=client)

        with pytest.raises(ValueError, match="nothing to shard"):
            _shard_by_listing.python_func(
                input_uri="gs://my-bucket/prefix",
                shard_count=2,
                output_prefix="gs://my-bucket/out/",
            )


class TestMergeShardOutputs:
    """Exercises _merge_shard_outputs's underlying function directly (bypassing the container)."""

    def test_writes_merged_manifest(self, mocker: MockerFixture) -> None:
        uploaded = {}
        mock_blob = MagicMock()
        mock_blob.upload_from_string.side_effect = lambda data, **kw: uploaded.setdefault(
            "data", data
        )
        bucket = MagicMock()
        bucket.blob.return_value = mock_blob
        client = MagicMock()
        client.bucket.return_value = bucket
        mocker.patch("google.cloud.storage.Client", return_value=client)

        result = _merge_shard_outputs.python_func(
            shard_outputs=["gs://b/shard-0.json", "gs://b/shard-1.json"],
            output_prefix="gs://my-bucket/out/",
        )

        assert result == "gs://my-bucket/out/merged_manifest.json"
        assert json.loads(uploaded["data"]) == ["gs://b/shard-0.json", "gs://b/shard-1.json"]

    def test_raises_on_non_gcs_output_prefix(self) -> None:
        with pytest.raises(ValueError, match="must be a gs:// URI"):
            _merge_shard_outputs.python_func(shard_outputs=[], output_prefix="s3://wrong")


class TestConfigDrivenBatchPipeline:
    def test_from_yaml_and_default_parameter_values(self, tmp_path: Path) -> None:
        config_path = tmp_path / "pipeline_config.yaml"
        config_path.write_text(yaml.dump(_valid_raw_config(tmp_path)), encoding="utf-8")

        pipeline = ConfigDrivenBatchPipeline.from_yaml(config_path)

        assert pipeline.default_parameter_values() == {"input_uri": "gs://my-bucket/raw-input"}
        output_path = pipeline.compile(tmp_path / "compiled.yaml")
        assert output_path.exists()
