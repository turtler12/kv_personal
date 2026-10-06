"""Freeze a metadata/code-only payload for one bounded direct layer diagnostic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REMOTE = Path("/home/ubuntu/model-mesh-20260926/qwen-granite-layer-correspondence-v1")
FLAGS = {
    k: False
    for k in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}


def binding(path, remote=None):
    raw = path.read_bytes()
    return {
        "path": str(remote or path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def build():
    helper_root = (
        BASE
        / "qwen-granite-cache-supervision-v1/feasibility-objective-contract-v2/upload-v1"
    )
    code = {
        name: HERE / name
        for name in (
            "audit_driver.py",
            "launch_diagnostic.py",
            "validate_diagnostic.py",
            "collect_diagnostic.py",
        )
    }
    for name in (
        "roster_runtime",
        "continuation_scoring",
        "transfer_runtime",
        "mesh_rendering",
        "mesh_architectures",
        "selected_layer_training",
    ):
        code[name + ".py"] = helper_root / ("helper-" + name + ".py")
    code["layer_metrics.py"] = BASE / "layer-correspondence-audit-v2/layer_metrics.py"
    metadata = {
        name: HERE / name
        for name in (
            "cases-v1.json",
            "source-availability-v1.json",
            "source-availability-independent-acceptance-v1.json",
            "source-availability-plan-v1.json",
            "PROPOSAL.md",
            "proposal-independent-review-v1.json",
            "code-independent-review-v1.json",
            "data-independent-acceptance-v1.json",
        )
    }
    review = json.loads(metadata["code-independent-review-v1.json"].read_text())
    if review["verdict"] != "APPROVE_DIRECT_LAYER_DIAGNOSTIC_CODE":
        raise ValueError("independent code review required")
    for name, path in code.items():
        expected = review["files"][name]
        actual = binding(path)
        if (
            actual["bytes"] != expected["bytes"]
            or actual["sha256"] != expected["sha256"]
        ):
            raise ValueError("reviewed code binding changed: " + name)
    accepted = json.loads(metadata["data-independent-acceptance-v1.json"].read_text())
    actual_data = binding(metadata["cases-v1.json"])
    if accepted.get("verdict") != "ACCEPT_EXACT_EXPOSED_TRAIN_DIAGNOSTIC_DATA" or any(
        actual_data[k] != accepted["data"][k] for k in ("bytes", "sha256")
    ):
        raise ValueError("accepted diagnostic data changed")
    payload = json.loads(metadata["cases-v1.json"].read_text())
    if set(payload["edges"]) != {"qwen3_to_granite"} or any(
        payload[k] is not False for k in FLAGS
    ):
        raise ValueError("diagnostic data scope changed")
    edge = payload["edges"]["qwen3_to_granite"]
    if len(edge["cases"]) != 128 or (edge["source_layers"], edge["target_layers"]) != (
        36,
        40,
    ):
        raise ValueError("diagnostic geometry changed")
    stage = HERE / "upload-v1"
    if (
        stage.exists()
        or (HERE / "protocol-gh200-v1.json").exists()
        or (HERE / "code-config-data-v1.tar.gz").exists()
    ):
        raise FileExistsError(
            "payload already frozen or partially built; inspect before any recovery"
        )
    stage.mkdir()
    for name, path in {**code, **metadata}.items():
        with (stage / name).open("xb") as target:
            target.write(path.read_bytes())

    def remote_bind(name):
        return binding(stage / name, REMOTE / "code-v1" / name)

    protocol = {
        "schema": "qwen-granite-layer-diagnostic-config/v1",
        "edge": "qwen3_to_granite",
        "host": "192.222.58.253",
        "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "output": str(REMOTE / "attempt-v1/run-v1"),
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "outer_timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "runtime_timeout_seconds": 780,
        "minimum_free_bytes": 50 * 1024**3,
        "allocator_limit_bytes": 44 * 1024**3,
        "process_ceiling_bytes": 43 * 1024**3,
        "minimum_host_available_bytes": 64 * 1024**3,
        "process_rss_ceiling_bytes": 64 * 1024**3,
        "disk_reserve_bytes": 30 * 1024**3,
        "cuda": {"external_owner_baseline": []},
        "code": {name: remote_bind(name) for name in code},
        "data": remote_bind("cases-v1.json"),
        "precision_helper": remote_bind("selected_layer_training.py"),
        "source_current_stats": remote_bind("source-availability-v1.json"),
        "availability_acceptance": remote_bind(
            "source-availability-independent-acceptance-v1.json"
        ),
        "prerequisites": {
            name: remote_bind(name) for name in metadata if name != "cases-v1.json"
        },
        **FLAGS,
    }
    write(stage / "protocol-gh200-v1.json", protocol)
    write(HERE / "protocol-gh200-v1.json", protocol)
    rows = {
        p.name: binding(p, REMOTE / "code-v1" / p.name) for p in sorted(stage.iterdir())
    }
    manifest = {
        "schema": "direct-layer-metadata-payload/v1",
        "files": rows,
        "new_tensor_files": 0,
        "new_tensor_bytes": 0,
        **FLAGS,
    }
    write(HERE / "upload-manifest-v1.json", manifest)
    with tarfile.open(HERE / "code-config-data-v1.tar.gz", "x:gz") as archive:
        for path in sorted(stage.iterdir()):
            archive.add(path, arcname=path.name, recursive=False)
    write(
        HERE / "bundle-receipt-v1.json",
        {
            "config": binding(HERE / "protocol-gh200-v1.json"),
            "manifest": binding(HERE / "upload-manifest-v1.json"),
            "archive": binding(HERE / "code-config-data-v1.tar.gz"),
            "files": len(rows),
            "new_tensor_files": 0,
            "new_tensor_bytes": 0,
            **FLAGS,
        },
    )
    print(
        json.dumps(
            {"files": len(rows), "config": binding(HERE / "protocol-gh200-v1.json")}
        )
    )


if __name__ == "__main__":
    build()
