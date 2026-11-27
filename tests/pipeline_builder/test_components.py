"""Tests for reusable KFP components and resource-configuration helpers.

Deliberately does NOT use `from __future__ import annotations`: functions
passed to `dsl.component`/`make_python_component` below need live type
annotations for KFP to introspect (see the note in pipeline_builder/components.py).
"""

from unittest.mock import MagicMock

import pytest
from kfp.dsl import PipelineTask

from sfl_vertex_pipelines.pipeline_builder import components
from sfl_vertex_pipelines.utils.config_schemas import AcceleratorType, MachineConfig


class TestApplyResources:
    def test_sets_cpu_and_memory(self) -> None:
        task = MagicMock(spec=PipelineTask)
        config = MachineConfig(cpu_limit=8.0, memory_limit_gb=32.0)

        result = components.apply_resources(task, config)

        task.set_cpu_limit.assert_called_once_with("8.0")
        task.set_memory_limit.assert_called_once_with("32G")
        assert result is task

    def test_rounds_fractional_memory_up(self) -> None:
        task = MagicMock(spec=PipelineTask)
        config = MachineConfig(memory_limit_gb=16.5)

        components.apply_resources(task, config)

        task.set_memory_limit.assert_called_once_with("17G")

    def test_sets_accelerator_when_configured(self) -> None:
        task = MagicMock(spec=PipelineTask)
        config = MachineConfig(accelerator_type=AcceleratorType.NVIDIA_T4, accelerator_count=2)

        components.apply_resources(task, config)

        task.set_accelerator_type.assert_called_once_with("NVIDIA_TESLA_T4")
        task.set_accelerator_limit.assert_called_once_with(2)

    def test_skips_accelerator_setters_when_none(self) -> None:
        task = MagicMock(spec=PipelineTask)
        components.apply_resources(task, MachineConfig())
        task.set_accelerator_type.assert_not_called()
        task.set_accelerator_limit.assert_not_called()


class TestMakePythonComponent:
    def test_wraps_function_as_kfp_component(self) -> None:
        def my_step(x: int, y: int) -> None:
            pass

        component = components.make_python_component(my_step, packages_to_install=["requests"])

        container = component.component_spec.implementation.container
        assert container.image == components.DEFAULT_BASE_IMAGE
        assert any("requests" in part for part in container.command)

    def test_custom_base_image(self) -> None:
        def my_step() -> None:
            pass

        component = components.make_python_component(my_step, base_image="python:3.12-slim")
        assert component.component_spec.implementation.container.image == "python:3.12-slim"


class TestPrebuiltComponents:
    def test_extract_bigquery_table_is_a_component(self) -> None:
        assert hasattr(components.extract_bigquery_table, "python_func")
        assert components.extract_bigquery_table.python_func.__name__ == "extract_bigquery_table"

    def test_validate_dataset_is_a_component(self) -> None:
        assert hasattr(components.validate_dataset, "python_func")
        assert components.validate_dataset.python_func.__name__ == "validate_dataset"


class TestValidateDatasetLogic:
    """Exercises validate_dataset's underlying function directly (bypassing the container)."""

    def test_passes_when_within_thresholds(self, tmp_path: object) -> None:
        import pandas as pd

        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1.0, None, 3.0, 4.0]})
        parquet_path = f"{tmp_path}/data.parquet"
        df.to_parquet(parquet_path, index=False)

        input_dataset = MagicMock()
        input_dataset.uri = parquet_path
        input_dataset.path = parquet_path
        metrics = MagicMock()

        components.validate_dataset.python_func(
            input_dataset=input_dataset,
            max_null_fraction=0.5,
            min_row_count=2,
            validation_metrics=metrics,
        )

        metrics.log_metric.assert_any_call("row_count", 4)

    def test_raises_on_too_few_rows(self, tmp_path: object) -> None:
        import pandas as pd

        df = pd.DataFrame({"a": [1]})
        parquet_path = f"{tmp_path}/data.parquet"
        df.to_parquet(parquet_path, index=False)

        input_dataset = MagicMock()
        input_dataset.uri = parquet_path
        input_dataset.path = parquet_path

        with pytest.raises(ValueError, match="below required minimum"):
            components.validate_dataset.python_func(
                input_dataset=input_dataset,
                max_null_fraction=0.5,
                min_row_count=1000,
                validation_metrics=MagicMock(),
            )

    def test_raises_on_excess_nulls(self, tmp_path: object) -> None:
        import pandas as pd

        df = pd.DataFrame({"a": [1, None, None, None]})
        parquet_path = f"{tmp_path}/data.parquet"
        df.to_parquet(parquet_path, index=False)

        input_dataset = MagicMock()
        input_dataset.uri = parquet_path
        input_dataset.path = parquet_path

        with pytest.raises(ValueError, match="exceeding max_null_fraction"):
            components.validate_dataset.python_func(
                input_dataset=input_dataset,
                max_null_fraction=0.1,
                min_row_count=1,
                validation_metrics=MagicMock(),
            )
