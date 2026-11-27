# Developer & Data Scientist Usage Guide

## Example A: a config-driven batch inference pipeline

This is the pattern for batch inference (CV or non-CV): split the model's
logic into stages, declare the pipeline's shape in a YAML file, and let
`ConfigDrivenBatchPipeline` build and run the DAG. Run everything below from
**your own model's repo** (not from inside `sfl-vertex-pipelines`), after
`pip install sfl-vertex-pipelines`.

### 1. Scaffold the repo

```bash
sfl-pipeline init-batch-pipeline \
  --stages preprocessing:sequential,inference:parallel:20,postprocessing:sequential \
  --pipeline-name churn-batch-inference
```

`name:mode` for a sequential stage, `name:parallel:shard_count` for a
parallel one. This generates:

```
scripts/
  preprocessing.py   # raise NotImplementedError until you fill it in
  inference.py
  postprocessing.py
pipeline_config.yaml  # TODO_-prefixed placeholders; rejected at load time until filled in
main.py                # thin driver -- rarely needs editing
requirements.txt        # already pins sfl-vertex-pipelines from Nexus
```

### 2. Implement each stage

Every stage function has the same required shape -- `input_uri` in,
`output_uri` string out -- regardless of whether it's a CV or tabular model:

```python
# scripts/inference.py
def inference(input_uri: str, output_prefix: str, model_uri: str) -> str:
    """model_uri is a static value, bound from pipeline_config.yaml's params:."""
    # Load your model however you like -- this framework doesn't care
    # (pickle, a checkpoint, an ONNX file, anything). Read input_uri,
    # write results under output_prefix, return the URI you wrote to.
    import joblib

    from sfl_vertex_pipelines.utils import gcs

    model = joblib.load(gcs.download_file(model_uri, "/tmp/model.joblib"))
    df = gcs.read_parquet(input_uri)
    predictions = model.predict(df)

    output_uri = f"{output_prefix}predictions.parquet"
    gcs.write_parquet(df.assign(prediction=predictions), output_uri)
    return output_uri
```

Any parameter beyond `input_uri`/`output_prefix` (like `model_uri` above)
must have a matching entry in that stage's `params:` in `pipeline_config.yaml`
-- the pipeline refuses to build otherwise, with a clear error naming the
missing or unexpected key.

If `inference` here runs with `execution_mode: parallel`, the framework
shards the objects under `input_uri` into `shard_count` manifests and calls
this exact same function once per shard -- nothing above changes. The stage
immediately after a parallel one receives a manifest URI (a JSON array of the
URIs each shard produced) as its `input_uri`, not a single data file.

### 3. Fill in pipeline_config.yaml

```yaml
pipeline:
  project_id: my-gcp-project
  region: us-central1
  pipeline_root: gs://my-bucket/pipeline-root
  pipeline_name: churn-batch-inference
  service_account: pipelines@my-gcp-project.iam.gserviceaccount.com

input_uri: gs://my-bucket/raw-input

stages:
  - name: preprocessing
    entrypoint: scripts.preprocessing:preprocessing
    execution_mode: sequential
    params:
      threshold: 0.5

  - name: inference
    entrypoint: scripts.inference:inference
    execution_mode: parallel
    shard_count: 20
    machine_config: {machine_type: n1-standard-8, accelerator_type: NVIDIA_TESLA_T4, accelerator_count: 1}
    packages_to_install: [scikit-learn==1.5.0, joblib]
    params:
      model_uri: gs://my-bucket/model.joblib

  - name: postprocessing
    entrypoint: scripts.postprocessing:postprocessing
    execution_mode: sequential
```

### 4. Run it

```bash
python main.py
```

or, equivalently, from the CLI / your own script:

```python
from sfl_vertex_pipelines.pipeline_builder.staged_pipeline import ConfigDrivenBatchPipeline

pipeline = ConfigDrivenBatchPipeline.from_yaml("pipeline_config.yaml")
job = pipeline.run(parameter_values={"input_uri": "gs://my-bucket/some-other-input"})
print(job.resource_name)
```

Passing `parameter_values` overrides `pipeline_config.yaml`'s `input_uri`
default for that one run -- the structural shape (stages, resources,
packages) stays in the YAML; only the runtime input varies per submission.

### Why this generalizes across CV and non-CV

Nothing in `GenericBatchPipeline` knows or cares what a stage's data looks
like -- every stage reads/writes `gs://` URIs (or BigQuery tables, if your
function's own logic treats `input_uri`/`output_uri` that way) and the
framework only threads strings between stages. A CV team's `inference` stage
might read/write GCS prefixes of image tensors; a tabular team's might
read/write a BigQuery table or Parquet file. The pipeline shape, the resource
config, the parallel fan-out mechanics, and the scaffold command are
identical either way -- only what each team's own `scripts/*.py` does inside
that contract differs.

### Hand-writing a pipeline directly

For cases that don't fit the staged/config-driven shape, subclass
`BasePipeline` directly and build the DAG yourself with `pipeline_builder`'s
reusable components:

```python
# pipelines/extract_and_validate.py
from kfp import dsl

from sfl_vertex_pipelines.pipeline_builder import BasePipeline
from sfl_vertex_pipelines.pipeline_builder.components import (
    apply_resources,
    extract_bigquery_table,
    validate_dataset,
)
from sfl_vertex_pipelines.utils.config_schemas import MachineConfig


class ExtractAndValidatePipeline(BasePipeline):
    def define(self):
        @dsl.pipeline(name=self.config.pipeline_name)
        def pipeline(table_id: str) -> None:
            extract_task = extract_bigquery_table(project=self.config.project_id, table_id=table_id)
            apply_resources(extract_task, MachineConfig(machine_type="n1-standard-8", cpu_limit=8))
            validate_dataset(
                input_dataset=extract_task.outputs["output_dataset"],
                max_null_fraction=0.1,
                min_row_count=1000,
            )

        return pipeline
```

See `examples/example_pipeline.py` for the full runnable version (including
`PipelineConfig` setup and submission), and the **Gotchas** section below --
it applies here too.

---

## Example B: cutting a release

Versions are **never** hand-edited -- `hatch-vcs` derives the package version
directly from git tags at build time, and `CHANGELOG.md` is generated from
Conventional Commits.

### 1. Make your change with a Conventional Commit message

```bash
git checkout -b feat/add-xgboost-support
# ...make changes to src/...
git add src/sfl_vertex_pipelines/pipeline_builder/components.py
git commit -m "feat(pipeline_builder): add XGBoost-specific resource defaults"
```

The commit-msg pre-commit hook (Commitizen) rejects non-conforming messages
before the commit is even created, so a typo here fails fast locally instead
of at release time. Prefixes: `feat:` (minor bump), `fix:` (patch bump),
`feat!:`/`BREAKING CHANGE:` footer (major bump), plus `docs:`, `chore:`,
`refactor:`, `test:`, `ci:` for everything else (no release triggered).

### 2. Open a PR, get it merged to `main`

CI (`.github/workflows/ci.yml`) runs ruff, mypy, pytest across Python
3.10/3.11/3.12, and a build check on every PR and push to `main`.

### 3. Cut the release

```bash
git checkout main && git pull
cz bump --changelog   # bumps CHANGELOG.md and creates an annotated tag, e.g. v1.4.0
git push origin main --follow-tags
```

`cz bump` inspects commits since the last tag to pick the next SemVer version
automatically (a `fix:` since `v1.3.2` bumps to `v1.3.3`; a `feat:` bumps to
`v1.4.0`; a breaking change bumps to `v2.0.0`), updates `CHANGELOG.md`, and
creates the `vX.Y.Z` tag matching `tag_format` in `pyproject.toml`.

### 4. CI builds and publishes to Nexus automatically

Pushing the tag triggers `.github/workflows/release.yml`, which re-runs the
full test suite against the tagged commit, builds the sdist/wheel (version
resolved from the tag via `hatch-vcs`), and uploads to the internal Nexus
PyPI repository using `NEXUS_PYPI_USERNAME`/`NEXUS_PYPI_PASSWORD` secrets
configured on the `release` GitHub Environment.

### 5. (Manual / local alternative) publish by hand

Only needed if you must publish outside CI (e.g. a hotfix from a laptop).
Create `~/.pypirc` (`chmod 600`) with your Nexus credentials, or leave
`username`/`password` blank and export `TWINE_USERNAME`/`TWINE_PASSWORD`
instead (preferred -- keeps credentials out of a file on disk):

```ini
# ~/.pypirc
[distutils]
index-servers =
    nexus

[nexus]
repository = https://nexus.sfl.internal/repository/pypi-internal/
username = <NEXUS_USERNAME>
password = <NEXUS_PASSWORD_OR_TOKEN>
```

```bash
pip install build twine
python -m build                        # version comes from the current git tag
twine check dist/*
twine upload --repository nexus dist/*
```

### 6. Consumers pick it up

```bash
pip install --upgrade sfl-vertex-pipelines \
  --index-url https://nexus.sfl.internal/repository/pypi-internal/simple/
```

---

## Gotchas

- **Never put `from __future__ import annotations` in a file that defines a
  `@dsl.component` or `@dsl.pipeline` function.** KFP v2 inspects these
  functions' type annotations as *live type objects* (e.g. to recognize
  `dsl.Output[dsl.Dataset]`). PEP 563's postponed evaluation turns every
  annotation into a plain string instead, and KFP's compiler then fails with
  `TypeError: Artifacts must have both a schema_title and a schema_version...
  Got: str`. This applies to any file that defines a `@dsl.component` or
  `@dsl.pipeline` function, including ones built with `make_python_component`,
  `BasePipeline.define()` with a nested `@dsl.pipeline` function inside, and a
  config-driven batch pipeline's `scripts/*.py` stage files (Example A) --
  their functions get wrapped as KFP components the same way. Python 3.10+'s
  native `list[...]` / `X | None` syntax works fine without the future
  import, so there's no real downside to leaving it out of these files.
- **Lightweight component function bodies must be fully self-contained.**
  KFP compiles a component by serializing the function's own source via
  `inspect.getsource` and re-executing it in an isolated container namespace.
  Only names imported or defined *inside* the function body are available --
  it cannot reference module-level constants, other functions, or closures
  from the file it's defined in. (This is why `extract_bigquery_table` is
  written with all its imports local to the function, and why a
  staged-pipeline stage function should import its own dependencies inside
  the function body too.)
- **A `@dsl.pipeline` function needs at least one component call in its
  body**, or compilation fails with `ValueError: Task is missing from pipeline.`
- **Every component/pipeline function must be defined in an importable
  `.py` file**, not typed at a REPL/`python -c` prompt -- `inspect.getsource`
  needs real source to read.
- **A staged-pipeline stage function's first two parameters must be named
  exactly `input_uri` and `output_prefix`** -- `ConfigDrivenBatchPipeline`
  validates this and raises a clear `ConfigurationError` naming the stage if
  not. Any further named parameters must each have a matching entry under
  that stage's `params:` in `pipeline_config.yaml`.
