"""Build the immutable GH200 token-alignment probe bundle."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AUDIT = ROOT / "layer-correspondence-audit-v1"
SAMPLES = AUDIT / "multisource-probe-v1/cleanup-retry-v1"
LATENT = ROOT / "qwen-phi-latent-bottleneck-probe-v1"
RECEIVER = ROOT / "qwen-phi-supervised-init-receiver-v1"
SELECTED = ROOT / "qwen-phi-selected-layer-comparison-v1/candidate-v5/upload-v1"
RECOVERY = ROOT / "qwen-phi-selected-layer-eval-recovery-v1"
REMOTE = Path("/home/ubuntu/model-mesh-20260926/qwen-phi-token-alignment-probe-v1/code-v1")

SOURCES = {
    "PLAN.md": HERE / "PLAN.md",
    "multi_source_probe.py": HERE / "multi_source_probe.py",
    "alignment_features.py": HERE / "alignment_features.py",
    "alignment_stats.py": HERE / "alignment_stats.py",
    "probe_math.py": LATENT / "probe_math.py",
    "queue_job.py": LATENT / "cublas-retry-v1/queue_job.py",
    "mesh_rendering.py": SELECTED / "mesh_rendering.py",
    "cases-v1.json": AUDIT / "cases-v1.json",
    "sample-manifest-v1.json": SAMPLES / "sample-manifest-v1.json",
    "sample-physical-completion-v1.json": SAMPLES / "physical-completion-v1.json",
    "sample-independent-acceptance-v1.json": SAMPLES / "independent-acceptance-v1.json",
    "source-physical-completion-v1.json": RECOVERY / "original-physical-closure-v1.json",
    "FROZEN-MAPPINGS.json": SELECTED / "FROZEN-MAPPINGS.json",
    "layer-audit-acceptance.json": SELECTED / "layer-audit-acceptance.json",
    "receiver-completion-acceptance-v1.json": (
        RECEIVER / "candidate-v5/completion-independent-acceptance-v1.json"
    ),
}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def bound(path: Path, remote: Path | None = None) -> dict[str, Any]:
    return {"path": str(remote or path), "bytes": path.stat().st_size, "sha256": sha(path)}


def _write(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        stream.flush()
        stream.close()
    temporary.replace(path)


def _normalized(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def build() -> dict[str, Any]:
    missing = [str(path) for path in SOURCES.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing frozen inputs: " + ", ".join(missing))
    upload = HERE / "upload-v1"
    if upload.exists():
        shutil.rmtree(upload)
    upload.mkdir()
    for name, source in SOURCES.items():
        shutil.copyfile(source, upload / name)
    code_names = [name for name in SOURCES if name.endswith(".py") or name == "PLAN.md"]
    input_names = [name for name in SOURCES if name.endswith(".json")]
    input_aliases = {
        "cases-v1.json": "cases",
        "sample-manifest-v1.json": "sample_manifest",
        "sample-physical-completion-v1.json": "sample_physical_completion",
        "sample-independent-acceptance-v1.json": "sample_independent_acceptance",
        "source-physical-completion-v1.json": "source_physical_completion",
        "FROZEN-MAPPINGS.json": "frozen_mappings",
        "layer-audit-acceptance.json": "layer_audit_acceptance",
        "receiver-completion-acceptance-v1.json": "receiver_completion_acceptance",
    }
    protocol: dict[str, Any] = {
        "schema": "qwen-phi-token-alignment-probe-protocol/v1",
        "worker_id": "gh200",
        "output_root": "/home/ubuntu/model-mesh-20260926/qwen-phi-token-alignment-probe-v1/attempt-v1/gh200",
        "timeout_seconds": 900,
        "code": {name: bound(upload / name, REMOTE / name) for name in code_names},
        "inputs": {
            input_aliases[name]: bound(upload / name, REMOTE / name) for name in input_names
        },
        "cuda": {
            "device": "cuda:0", "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "protected_pid": 25085, "minimum_free_bytes": 12 * 2**30,
            "allocator_limit_bytes": 8 * 2**30, "process_ceiling_bytes": 10 * 2**30,
            "host_rss_ceiling_bytes": 32 * 2**30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769, "inode": 19190451,
        },
        "splits": {"fit": 32, "selection": 32, "validation": 64, "samples_per_document": 8},
        "math": {
            "ridge_fraction": 0.01, "bootstrap_seed": 2026100213,
            "bootstrap_samples": 10000, "mean_gain_minimum": 0.02,
            "positive_layers_minimum": 20,
        },
        "mapping": {
            "name": "primary_monotone",
            "source_layers": [
                1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
                23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35,
            ],
            "anchor_source_layer": 0,
        },
        "flags": {key: False for key in (
            "quality_certified", "qualification_allowed", "route_qualified",
            "promotion_allowed", "winner_selected",
        )},
    }
    protocol_path = HERE / "protocol-gh200-v1.json"
    _write(protocol_path, protocol)
    shutil.copyfile(protocol_path, upload / protocol_path.name)
    archive = HERE / "code-config-data-v1.tar.gz"
    with tempfile.NamedTemporaryFile("wb", dir=HERE, delete=False) as raw:
        temporary = Path(raw.name)
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as stream:
                for path in sorted(upload.iterdir()):
                    stream.add(path, arcname=path.name, filter=_normalized)
    temporary.replace(archive)
    files = {path.name: bound(path, REMOTE / path.name) for path in sorted(upload.iterdir())}
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(REMOTE),
        "contains_tensors": False,
        "files": files,
    }
    _write(HERE / "upload-manifest-v1.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
