from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

HERE = Path(__file__).resolve().parent


def load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "run_resource_projection_under_test", HERE / "run_resource_projection.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_actual_accepted_metadata_reproduces_projection() -> None:
    module = load()
    projection, inputs = module.build_projection()

    assert projection["cases"] == 64
    assert projection["metric_rows"] == 10240
    assert projection["historical_tensor_files_hashed"] == 0
    assert projection["tensor_files_created"] == 0
    assert inputs["metadata_files_read"] == 8
    assert inputs["tensor_files_read"] == 0
    assert inputs["tensor_files_hashed"] == 0
    assert set(inputs["inputs"]) == set(module.INPUTS)


def test_exclusive_canonical_publication(tmp_path: Path) -> None:
    module = load()
    paths = module.write_projection(tmp_path)

    for path in paths:
        raw = path.read_bytes()
        assert raw.endswith(b"\n")
        assert (
            json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")).encode()
            == raw[:-1]
        )
    with pytest.raises(FileExistsError):
        module.write_projection(tmp_path)
