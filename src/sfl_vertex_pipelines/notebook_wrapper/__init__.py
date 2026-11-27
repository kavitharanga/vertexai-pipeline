"""Jupyter notebook-to-pipeline bridge: execute, scaffold, and wrap ``.ipynb`` files.

- :mod:`~sfl_vertex_pipelines.notebook_wrapper.executor`: local Papermill
  execution helpers for dry-running a notebook before wrapping it.
- :mod:`~sfl_vertex_pipelines.notebook_wrapper.component_factory`: wraps a
  GCS-hosted notebook as a KFP v2 pipeline component.
- :mod:`~sfl_vertex_pipelines.notebook_wrapper.cli`: the ``sfl-pipeline`` CLI
  (upload + scaffold, local dry run, compile, submit).
"""

from __future__ import annotations

from sfl_vertex_pipelines.notebook_wrapper.component_factory import create_notebook_component

__all__ = ["create_notebook_component"]
