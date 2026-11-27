# sfl-vertex-pipelines

Internal MLOps framework that standardizes how the SFL Data Science team
builds, tests, and ships Vertex AI pipelines.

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
- **`utils`** - GCS and BigQuery I/O helpers, structured JSON logging, Vertex
  AI Experiment tracking, and Pydantic config schemas.

See [`docs/usage_guide.md`](docs/usage_guide.md) for a full walkthrough:
scaffolding a config-driven batch inference pipeline (Example A) and cutting
a release (Example B).

## Install (internal Nexus)

```bash
pip install sfl-vertex-pipelines --index-url https://nexus.sfl.internal/repository/pypi-internal/simple/
```

## Quickstart

```bash
sfl-pipeline init-batch-pipeline \
  --stages preprocessing:sequential,inference:parallel:20,postprocessing:sequential \
  --pipeline-name churn-batch-inference
```

Generates `scripts/*.py` stage stubs, a `pipeline_config.yaml`, `main.py`,
and `requirements.txt` in the current directory. Fill in each stage function
and the YAML's `TODO_`-prefixed values, then:

```python
from sfl_vertex_pipelines.pipeline_builder.staged_pipeline import ConfigDrivenBatchPipeline

pipeline = ConfigDrivenBatchPipeline.from_yaml("pipeline_config.yaml")
job = pipeline.run(parameter_values=pipeline.default_parameter_values())
print(job.resource_name)
```

See [`docs/usage_guide.md`](docs/usage_guide.md) for the full walkthrough,
including the stage contract, parallel fan-out, and the config schema.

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
the full release workflow, including Nexus publishing.

## License

Proprietary and confidential - internal use only. See [`LICENSE`](LICENSE).
