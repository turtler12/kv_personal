from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def load(name: str, filename: str | None = None):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{filename or name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_actual_subprocess_receives_cublas_before_import():
    queue = load("queue_job")
    source = {"PATH": os.environ["PATH"], "CUBLAS_WORKSPACE_CONFIG": ":16:8"}
    completed = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ['CUBLAS_WORKSPACE_CONFIG'])"],
        env=queue.child_environment(source), capture_output=True, text=True, check=True,
    )
    assert completed.stdout.strip() == ":4096:8"


def test_retry_changes_only_queue_and_remote_roots():
    builder = load("build_retry")
    manifest = builder.build()
    parent = json.loads((builder.PARENT / "protocol-gh200-v1.json").read_text())
    retry = json.loads((HERE / "protocol-gh200-v1.json").read_text())
    assert retry["output_root"] == builder.OUTPUT
    for key in set(parent) - {"output_root", "code", "inputs"}:
        assert retry[key] == parent[key]
    for name, parent_binding in parent["code"].items():
        retry_binding = retry["code"][name]
        if name == "queue_job.py":
            assert retry_binding["sha256"] != parent_binding["sha256"]
        else:
            assert retry_binding["sha256"] == parent_binding["sha256"]
        assert Path(retry_binding["path"]).parent == builder.REMOTE
    for name, parent_binding in parent["inputs"].items():
        assert retry["inputs"][name]["sha256"] == parent_binding["sha256"]
    assert manifest["delta"] == {"cublas_workspace_config": ":4096:8",
                                  "science_changed": False, "runtime_changed": False,
                                  "inputs_changed": False}


def test_retry_bundle_is_deterministic_and_exact():
    builder = load("build_retry_exact", "build_retry")
    first = builder.build()
    archive_sha = first["archive"]["sha256"]
    second = builder.build()
    assert second["archive"]["sha256"] == archive_sha
    for record in second["files"].values():
        path = HERE / "upload-v1" / Path(record["path"]).name
        assert path.stat().st_size == record["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
