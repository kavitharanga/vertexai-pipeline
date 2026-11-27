"""Toy stage functions used as entrypoints by staged_pipeline tests.

Deliberately does NOT use `from __future__ import annotations`: these get
wrapped as KFP components by `make_python_component`, which needs live type
annotations (see the note in pipeline_builder/components.py).
"""


def preprocess(input_uri: str, output_prefix: str, threshold: float) -> str:
    """Toy preprocessing stage used by staged_pipeline tests."""
    return f"{output_prefix}preprocessed.parquet"


def infer(input_uri: str, output_prefix: str, model_uri: str) -> str:
    """Toy inference stage used by staged_pipeline tests."""
    return f"{output_prefix}predictions.parquet"


def postprocess(input_uri: str, output_prefix: str) -> str:
    """Toy postprocessing stage used by staged_pipeline tests."""
    return f"{output_prefix}final.parquet"


def wrong_signature(not_input_uri: str, not_output_prefix: str) -> str:
    """A stage function violating the required input_uri/output_prefix contract."""
    return not_output_prefix
