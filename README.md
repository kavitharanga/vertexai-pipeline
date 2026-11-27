# sfl-vertex-pipelines

Internal MLOps framework that standardizes how the SFL Data Science team
builds, tests, and ships Vertex AI pipelines from Jupyter notebooks.

## What this gives you

- **`pipeline_builder`** - a `BasePipeline` class, reusable KFP v2 components
  (BigQuery extraction, dataset validation), and a compiler/submission runner,
  so pipeline code never re-implements Vertex AI boilerplate.
- **`pipeline_builder.staged_pipeline`** - a config-driven, multi-stage batch
  pipeline (`GenericBatchPipeline`/`ConfigDrivenBatchPipeline`): declare an
  ordered list of stages (each a plain Python function) in a
  `pipeline_config.yaml`, with per-stage `sequential` or `parallel`
  (sharded fan-out) execution. Generalizes batch inference for both CV and
  non-CV models -- the pipeline shape doesn't change, only what each stage's
  function does.
- **`notebook_wrapper`** - wraps a data scientist's `.ipynb` as a production
  pipeline component via Papermill, with a `sfl-pipeline` CLI to scaffold,
  dry-run, compile, and submit.
- **`utils`** - GCS and BigQuery I/O helpers, structured JSON logging, Vertex
  AI Experiment tracking, and Pydantic config schemas.

See [`docs/usage_guide.md`](docs/usage_guide.md) for a full walkthrough:
wrapping a notebook into a pipeline (Example A), cutting a release
(Example B), and scaffolding a config-driven batch inference pipeline
(Example C).

## Install (internal Nexus)

```bash
pip install sfl-vertex-pipelines --index-url https://nexus.sfl.internal/repository/pypi-internal/simple/
```

## Quickstart

```python
from kfp import dsl

from sfl_vertex_pipelines.notebook_wrapper import create_notebook_component
from sfl_vertex_pipelines.pipeline_builder import BasePipeline
from sfl_vertex_pipelines.utils import PipelineConfig

train_component = create_notebook_component(
    "train-churn-model",
    packages_to_install=["scikit-learn==1.5.0"],
)


class ChurnTrainingPipeline(BasePipeline):
    def define(self):
        @dsl.pipeline(name=self.config.pipeline_name)
        def pipeline(notebook_uri: str, parameters_json: str) -> None:
            train_component(
                notebook_gcs_uri=notebook_uri,
                parameters_json=parameters_json,
                kernel_name="python3",
            )

        return pipeline


config = PipelineConfig(
    project_id="my-gcp-project",
    pipeline_root="gs://my-bucket/pipeline-root",
    pipeline_name="churn-training",
)
job = ChurnTrainingPipeline(config).run(
    parameter_values={
        "notebook_uri": "gs://my-bucket/notebooks/train_churn_model.ipynb",
        "parameters_json": '{"learning_rate": 0.01, "n_estimators": 200}',
    }
)
```

## Development

```bash
git clone <repo-url> && cd sfl-vertexai-pipeline
pip install -e ".[dev]"
pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push
pytest
```

## Releasing

Versions are derived from git tags (`hatch-vcs`) -- there is no version
string to hand-edit anywhere in the repo. See
[`docs/usage_guide.md`](docs/usage_guide.md#example-b-cutting-a-release) for
the full release workflow, and [`nexus/.pypirc.template`](nexus/.pypirc.template)
for local Nexus publishing credentials.

## License

Proprietary and confidential - internal use only. See [`LICENSE`](LICENSE).
