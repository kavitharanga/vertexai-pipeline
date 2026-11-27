"""Runnable example: a BigQuery-extract -> validate pipeline using built-in components.

Does NOT use `from __future__ import annotations` -- see the "Gotchas"
section in docs/usage_guide.md for why that breaks `@dsl.pipeline`/
`@dsl.component` introspection.

Run it with:

    python examples/example_pipeline.py \\
        --project my-gcp-project \\
        --pipeline-root gs://my-bucket/pipeline-root \\
        --table-id my-project.dataset.table
"""

import argparse

from kfp import dsl

from sfl_vertex_pipelines.pipeline_builder import BasePipeline
from sfl_vertex_pipelines.pipeline_builder.components import (
    apply_resources,
    extract_bigquery_table,
    validate_dataset,
)
from sfl_vertex_pipelines.utils.config_schemas import MachineConfig, PipelineConfig


class ExtractAndValidatePipeline(BasePipeline):
    """Extracts a BigQuery table to GCS, then gates on row count / null rate."""

    def define(self):
        @dsl.pipeline(
            name=self.config.pipeline_name,
            description="Extract a BigQuery table and validate it meets quality thresholds.",
        )
        def pipeline(
            table_id: str,
            max_null_fraction: float = 0.1,
            min_row_count: int = 1000,
        ) -> None:
            extract_task = extract_bigquery_table(
                project=self.config.project_id,
                table_id=table_id,
            )
            apply_resources(extract_task, MachineConfig(machine_type="n1-standard-8", cpu_limit=8))

            validate_dataset(
                input_dataset=extract_task.outputs["output_dataset"],
                max_null_fraction=max_null_fraction,
                min_row_count=min_row_count,
            )

        return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--pipeline-root", required=True)
    parser.add_argument("--table-id", required=True)
    parser.add_argument("--sync", action="store_true", help="Block until the run completes.")
    args = parser.parse_args()

    config = PipelineConfig(
        project_id=args.project,
        region=args.region,
        pipeline_root=args.pipeline_root,
        pipeline_name="extract-and-validate-example",
    )
    pipeline = ExtractAndValidatePipeline(config)

    if args.sync:
        job = pipeline.run(parameter_values={"table_id": args.table_id})
    else:
        job = pipeline.submit(parameter_values={"table_id": args.table_id})

    print(f"Submitted: {job.resource_name or '(resource name pending)'}")


if __name__ == "__main__":
    main()
